
import numpy as np
import torch
import torch.distributions as  torchd

import rl_essential.base as rl_base 
import rl_essential.utils as rl_utils

from .models import Unet4Maj


class Agent(rl_base.Agent):
    def __init__(self, model: Unet4Maj | dict):
        super().__init__()
        self.model: Unet4Maj = rl_utils.get_cls_instance(model) if isinstance(model, dict) else model 
        self.index = None

    def set_weights(self, weights=None, index=None):
        if weights is not None:
            self.model.set_weights(weights)
            self.index = index

    def get_weights(self):
        return self.model.get_weights(), self.index
    
    @property
    def agent_id(self) -> str:
        return self.model.name
    
    @torch.no_grad()
    def sample(self, feature: dict[str, np.ndarray]) -> dict[str, int|float|np.ndarray]:
        if hasattr(self.model, "eval"):
            self.model.eval()
        
        feature = rl_utils.to_tensor(feature, unsqueeze=0)
        policy, value = self.model.get_policy_value(feature)
        action_idx = policy.sample()
        log_prob = policy.log_prob(action_idx)
        ret_info = {
            "action": action_idx.item(),
            "behavior_log_prob": log_prob.item(),
            "value": value.mean[0].numpy(),
        }
        return ret_info
    
    @torch.no_grad()
    def predict(self, feature: dict[str, np.ndarray| dict], explore: bool=False) -> dict[str, int|float]:
        if hasattr(self.model, "eval"):
            self.model.eval()

        feature = rl_utils.to_tensor(feature, unsqueeze=0)
        policy = self.model.get_policy(feature)
        # get action
        if explore:
            action_idx = policy.sample()
        else:
            action_idx = torch.argmax(policy.logits)
        prob = torch.exp(policy.log_prob(action_idx))
        return {"action": action_idx.item(), "prob": prob.item()}