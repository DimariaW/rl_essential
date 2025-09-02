

import logging
import random
import numpy as np
from collections import defaultdict
import ray

import rl_essential.utils as rl_utils
import rl_essential.distributed as rl_dist

from .env import ChineseStandardMahjongEnv
from .agent_v2 import Agent

debugger = logging.getLogger('debugger')


class Actor(rl_dist.Actor4Sample):
    def __init__(self,
                 *args,
                 model_router_weights_path: str,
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
        
        self.env = ChineseStandardMahjongEnv()
        self.agents = [Agent(model_router_weights_path) for _ in range(4)]


    def sample(self, model_id_weights: tuple[tuple[str, int], ray.ObjectRef]) -> tuple[list, dict[str, float]]:
        for agent in self.agents:
            agent.model.set_weights(ray.get((model_id_weights[1])))
        moments = []
        for _ in range(random.randint(self.num_episodes[0], self.num_episodes[1])):
            moms = self._sample()
            moms_processed = self.post_process_moments(moms)
            moments.extend(moms_processed)
        return moments, None
    
    def _sample(self) -> dict[int, list[dict[str, np.ndarray|int|float|dict]]]:
        moms = defaultdict(list)

        score = self.env.reset()
        for agent in self.agents:
            agent.reset()
        
        while True:
            responses, tmp_moms = [], []
            for i in range(4):
                resp, tmp_mom = self.agents[i].response(self.env.requests[i], sample=True, state_list=None)
                responses.append(resp)
                tmp_moms.append(tmp_mom)
            
            res = self.env.step(responses)
            if res is not None:
                score, fan_score, event, event2 = res
                for i in range(4):
                    moms[i].append(tmp_moms[i][0] | {"reward": {f"value_{j}": event[(i+j)%4] for j in range(1)}})
                break
            else:
                for i in range(4):
                    moms[i].append(tmp_moms[i][0] | {"reward": {f"value_{j}": 0. for j in range(1)}})
                    if len(tmp_moms[i]) == 2:
                        code, player = self.env.requests[i].split()[:2]
                        if player == str(i):
                            moms[i].append(tmp_moms[i][1] | {"reward": {f"value_{j}": 0. for j in range(1)}})      
        return moms
            
    def post_process_moments(self, moms: dict[int, list[dict[str, np.ndarray|int|float|dict]]]) -> list[dict[str, np.ndarray|int|float|dict]]:
        ret_moms = []
        for per_moms in moms.values():
            next_value_mc = {f"value_{i}": 0. for i in range(1)}
            next_value_bootstrap = {f"value_{i}": 0. for i in range(1)}
            for per_mom in reversed(per_moms):
                reward = per_mom['reward']
                next_value_mc = {f"value_{i}": reward[f"value_{i}"] + \
                                     self.lbd * next_value_mc[f"value_{i}"] + (1-self.lbd) * next_value_bootstrap[f"value_{i}"] for i in range(1)}
                if "feature" not in per_mom:
                    next_value_bootstrap = {k: v for k, v in next_value_mc.items()}
                else:
                    next_value_bootstrap = {k: v for k, v in per_mom['value'].items()}
                    ret_moms.append({
                        "feature": per_mom['feature'],
                        'action': per_mom['action'],
                        "behavior_log_prob": per_mom['behavior_log_prob'],
                        "adv": next_value_mc["value_0"] - next_value_bootstrap["value_0"],
                        "value_target": next_value_mc, 
                })
        return ret_moms