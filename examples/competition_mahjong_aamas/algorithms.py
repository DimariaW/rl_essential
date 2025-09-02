
import numpy as np
import torch
import torch.distributions as torchd

import rl_essential.distributed as rl_dist
import rl_essential.utils as rl_utils
from grocery.models import HLGauss
from grocery.functional import self_regularized_policy_optimization_loss, entropy_loss

from typing import Callable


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
        return {"ef": self.ef, "lr": self.lr}
    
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

        value_loss = -value.log_prob(value_target)
        value_loss = torch.mean(value_loss)


        return self.max_grad_norm * torch.mean(ac_loss + self.ef * entr_loss + self.vf * value_loss), \
            {"ac_loss": ac_loss.item(), 
             "value_loss": value_loss.item(), "value": torch.mean(value.mean).item(), "value_target": torch.mean(value_target).item(),
             "entropy": -entr_loss.item(), 
             "clipped_ratio": clipped_ratio.item()}
