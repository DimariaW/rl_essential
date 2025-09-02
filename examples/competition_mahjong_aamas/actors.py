
import logging
import random
import numpy as np
from collections import defaultdict
import ray

import rl_essential.utils as rl_utils
import rl_essential.distributed as rl_dist

from .env_wrapper import EnvMahjong
from .agents import Agent

debugger = logging.getLogger('debugger')


class Actor(rl_dist.Actor4Sample):
    def __init__(self,
                 *args,
                 env_cfg: dict | EnvMahjong,
                 agent_cfg: dict | Agent,
                 num_episodes: tuple[int, int],
                 lbd: float,
                 packed_len : int = 1
                 ):
        """
        actor只关心agent和env
        """
        super().__init__(*args, packed_len)
        rl_utils.set_process_logger('debugger')

        self.num_episodes = num_episodes
        self.lbd = lbd
        self.env: EnvMahjong = rl_utils.get_cls_instance(env_cfg) if isinstance(env_cfg, dict) else env_cfg
        self.agent: Agent = rl_utils.get_cls_instance(agent_cfg) if isinstance(agent_cfg, dict) else agent_cfg

    def sample(self, model_id_weights: tuple[tuple[str, int], ray.ObjectRef]) -> tuple[list, dict[str, float]]:
        self.agent.set_weights(ray.get(model_id_weights[1]))
        moments = []
        for _ in range(random.randint(self.num_episodes[0], self.num_episodes[1])):
            moms = self._sample()
            moms_processed = self.post_process_moments(moms)
            moments.extend(moms_processed)
        return moments, None
    
    def _sample(self) -> dict[int, list[dict[str, np.ndarray|int|float|dict]]]:
        moms = defaultdict(list)
        obs,  player = self.env.reset() 
        while True:
            action_infos = self.agent.sample(obs)
            # step
            next_obs, next_player = self.env.step(action_infos['action'])
            is_over = self.env.is_over()
            if is_over:
                reward = self.env.get_payoffs()
            else:
                reward = np.zeros(4)
          
            for p in range(4):
                if p == player:
                    moms[p].append({"feature": obs} | action_infos | {"reward": reward[p]})
                else:
                    moms[p].append({"reward": reward[p]})
            
            obs = next_obs
            player = next_player
            if is_over:
                break
        return moms
            
    def post_process_moments(self, moms: dict[int, list[dict[str, np.ndarray|int|float|dict]]]) -> list[dict[str, np.ndarray|int|float|dict]]:
        ret_moms = []
        for per_moms in moms.values():
            interm_reward, next_adv, next_value = 0., 0., 0.
            for per_mom in reversed(per_moms):
                interm_reward += per_mom['reward']
                if "feature" not in per_mom:
                    continue
                curr_td = interm_reward + next_value - per_mom['value']
                curr_adv = curr_td + self.lbd * next_adv
                curr_value_target = curr_adv + per_mom['value']
                ret_moms.append({
                    "feature": per_mom['feature'],
                    'action': per_mom['action'],
                    "behavior_log_prob": per_mom['behavior_log_prob'],
                    "adv": curr_adv,
                    "value_target": curr_value_target, 
                })
                interm_reward, next_adv, next_value = 0., curr_adv, per_mom['value']
        return ret_moms
