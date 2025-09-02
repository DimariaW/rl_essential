
import numpy as np
import rlcard
    

class EnvMahjong:
    def __init__(self):
        self.env = rlcard.make('mahjong')
        self.obs_shape = (6*4+5, 34)
        self.num_legal_actions = 38
        self.num_players = 4
    
    def reset(self):
        state, player = self.env.reset()
        obs = self._get_observation(state, player)
        return obs, player
    
    def step(self, action: int):
        state, player = self.env.step(action)
        obs = self._get_observation(state, player)
        return obs, player
    
    def is_over(self) -> bool:
        return self.env.is_over()
    
    def get_payoffs(self) -> np.ndarray:
        payoffs = self.env.get_payoffs()
        return payoffs

    def _get_observation(self, state: dict[str, np.ndarray|dict], player: int) -> dict[str, np.ndarray]:
        # obs
        _obs = state['obs']
        assert np.isin(_obs, [0, 1]).all()
        # legal actions
        _legal_actions = np.array([False]*38)
        _legal_actions_obs = np.zeros((34, 5), dtype=np.int8)
        for _action in state['legal_actions']:
            _legal_actions[_action] = True
            if _action < 34:
                _legal_actions_obs[_action, 0] = 1
            else:
                _legal_actions_obs[:, _action-33] = 1
        # 
        _relative_idx =[0, 1] + [2 + (i+player)%self.num_players for i in range(self.num_players)]

        _obs = np.concatenate([_obs[i] for i in _relative_idx] + [_legal_actions_obs], axis=-1, dtype=np.int8)
        _obs = np.transpose(_obs, (1, 0))
        return {"feature": _obs, "action_mask": _legal_actions}
    
