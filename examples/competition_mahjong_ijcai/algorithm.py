
import numpy as np
import torch
import torch.distributions as torchd

import rl_essential.distributed as rl_dist
import rl_essential.utils as rl_utils
from grocery.models import HLGauss
from grocery.functional import self_regularized_policy_optimization_loss, entropy_loss

from typing import Callable

import pickle
import zlib
import random


class BatchMaker4PackedMomentsPostCompress:
    def __call__(self, index_moms: tuple[int, list]):
        return self.make_batch(index_moms)

    @rl_utils.wrap_logging_time
    def make_batch(self, index_moms: tuple[int, list]) -> tuple[int, bytes]:
        index, packed_moms = index_moms
        moms = []
        for packed_mom in packed_moms:
            moms.extend(pickle.loads(zlib.decompress(packed_mom)))
        batch = rl_utils.batchify(moms)
        # shuffle
        suits = [0, 1, 2]
        random.shuffle(suits)
        swap_19 = True if random.random() < 0.5 else False
        shuffle_idx = []
        for s in suits:
            shuffle_idx.extend([s*9+(i if not swap_19 else 8-i) for i in range(9)])
        shuffle_idx.extend([27, 28, 29, 30, 31, 32, 33])
        
        feature = batch['feature']['feature']
        feature = feature.reshape((feature.shape[0], feature.shape[1], 36))
        feature = feature[:, :, np.array(shuffle_idx + [34, 35])]
        feature = feature.reshape((feature.shape[0], feature.shape[1], 4, 9))

        batch['feature']['feature'] = feature
        #batch['feature']['oracle_feature'] = batch['feature']['oracle_feature'][:, :, np.array(shuffle_idx)]
        
        shuffle_idx4action = shuffle_idx + [34+i for i in shuffle_idx] + [68+i for i in shuffle_idx] + [102+i for i in shuffle_idx] + [136, 137, 138, 139]
        batch['feature']['action_mask'] = batch['feature']['action_mask'][:, np.array(shuffle_idx4action)]
        
        inv_shuffle_idx4action = [-1] * 140
        for i, idx in enumerate(shuffle_idx4action):
            inv_shuffle_idx4action[idx] = i
        batch['action'] = np.array(inv_shuffle_idx4action)[batch['action']]
        
        batch = zlib.compress(pickle.dumps(batch))
        return index, batch


class SRPO(rl_dist.Algorithm):
    def __init__(self, 
                 *args,
                 # receiver
                 num_receiver_process: int = 1,
                 # forward
                 use_amp: bool = True, 
                 # actor loss parameters
                 rho_epsilon: float = 0.2,
                 rho_eta: float = 2.0,
                 threshold: float = 8.0,
                 mix_random_ratio: float = 0.0,
                 temperature: float = 1.,
                 hedge_coef: float = 1.0,
                 # vf, ef
                 vf: float = 1.0,
                 ef: float = 0.01,
                 # grad
                 grad_accumulation_steps: int = 1,
                 max_grad_norm: float = 32768.,
                 # lr
                 lr: float = 2.5e-4,
                 ):
        
        super().__init__(*args, 
                         num_receiver_process=num_receiver_process, 
                         use_amp=use_amp, 
                         gradient_accumulation_steps=grad_accumulation_steps, 
                         max_grad_norm=max_grad_norm, lr=lr)
        
        self.rho_epsilon = rho_epsilon
        self.rho_eta = rho_eta
        self.threshold = threshold
        self.mix_random_ratio = mix_random_ratio
        self.temperature = temperature
        self.hedge_coef = hedge_coef

        self.vf = vf
        self.ef = ef
    
    def update_hyperparameters(self, index):
        if not hasattr(self, 'base'):
            self.base = [50000, 100000]
        
        max_lr, min_lr = 3e-5, 1e-5
        self.ef = 0.01
        
        if index < self.base[0]:
            for param_group in self.optim.param_groups:
                param_group['lr'] = max_lr
                self.lr = max_lr
        
        else:
            lr = float(min_lr + 0.5 * (max_lr - min_lr) * (1 + np.cos(np.pi * (index-self.base[0]) / self.base[1])))
            for param_group in self.optim.param_groups:
                param_group['lr'] = lr
                self.lr = lr
        
        if index >= self.base[0] + self.base[1]:
            self.base[0] += self.base[1]
            self.base[1] *= 2

        return {"ef": self.ef, "lr": self.lr, "base": self.base[0], "cycle": self.base[1]}

    
    @rl_utils.wrap_logging_time()
    def forward_loss(self, batch):
        feature, action, behavior_log_prob, adv, value_target =\
            batch['feature'], batch['action'], batch['behavior_log_prob'], batch['adv'] ,batch['value_target']
        
        logits, value = self.ddp_model(feature)
        adv = (adv - adv.mean()) / torch.clip(adv.std(), min=0.001)
        ac_loss, clipped = self_regularized_policy_optimization_loss(logits, 
                                                                     action, 
                                                                     behavior_log_prob,
                                                                     adv, 
                                                                     action_mask=feature['action_mask'], 
                                                                     temperature = self.temperature,
                                                                     mix_random_ratio=self.mix_random_ratio,
                                                                     threshold=self.threshold,
                                                                     rho_epsilon=self.rho_epsilon,
                                                                     rho_eta=self.rho_eta,
                                                                     hedge_coef=self.hedge_coef)
        ac_loss = torch.mean(ac_loss)
        clipped_ratio = torch.mean(clipped.type(torch.float32))

        entr_loss = entropy_loss(logits, action_mask=feature['action_mask'])
        entr_loss = torch.mean(entr_loss)   

        value_loss = None
        value_loss_info = {}
        for k, v in value.items():
            _value_loss = -torch.mean(v.log_prob(value_target[k]))
            if value_loss is None:
                value_loss = _value_loss
            else:
                value_loss += _value_loss
            value_loss_info[f"value_loss_{k}"] = _value_loss.item()
            value_loss_info[f"value_{k}"] = torch.mean(v.mean).item()
            value_loss_info[f"value_target_{k}"] = torch.mean(value_target[k]).item()


        return self.max_grad_norm * (ac_loss + self.ef * entr_loss + self.vf * value_loss), \
            {"ac_loss": ac_loss.item(),
             "entropy": -entr_loss.item(), 
             "clipped_ratio": clipped_ratio.item()} | value_loss_info