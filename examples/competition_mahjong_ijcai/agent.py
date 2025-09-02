
import random
import numpy as np
from typing import Literal
from collections import Counter, OrderedDict, defaultdict

from MahjongGB import MahjongFanCalculator


IDX2TILE = [
    *('W%d' % (i + 1) for i in range(9)),
    *('T%d' % (i + 1) for i in range(9)),
    *('B%d' % (i + 1) for i in range(9)),
    *('F%d' % (i + 1) for i in range(4)),
    *('J%d' % (i + 1) for i in range(3))
    ]

TILE2IDX = {c: i for i, c in enumerate(IDX2TILE)}

ALL_TILES = [4] * len(IDX2TILE)

IDX2ACTION = [f'PLAY {c}' for c in IDX2TILE] + \
    [f'GANG {c}' for c in IDX2TILE] + \
        [f'BUGANG {c}' for c in IDX2TILE] + \
            [f'CHI {c}' for c in IDX2TILE] + \
                ['PENG', 'GANG', 'PASS', 'HU']

ACTION2IDX = {c: i for i, c in enumerate(IDX2ACTION)}


class State:
    def __init__(self):
        # 方位
        self.seat_wind: int = None
        self.prevalent_wind: int = None
        self.dealer = None # 庄家方位
        # 手牌
        self.hand: list[str] = []
        # 副露
        self.packs: list[list[tuple[str, str, int]]] = [[] for _ in range(4)]
        self.packs_details: list[list[tuple[str, str, int]]] = [[] for _ in range(4)]
        # 弃牌
        self.discard: list[list] = [[] for _ in range(4)]
        # 公共牌
        self.shown_tile_cnt: dict[str, int] = {tile: 0 for tile in IDX2TILE}  # 公开牌
        # 牌墙
        self.tile_wall: list[int] = [0] * 4
        # 状态
        self.curr_state_str: Literal['PLAY', 'ANGANG', 'BUGANG', 'GANG', 'CHI', 'PENG', 'DRAW'] = None
        self.curr_tile: str = None  # 当前牌
        self.curr_tile_from: int = None  # 当前牌来源方位

        self.wall_last = False # 下家牌墙是否为空
        self.is_about_kong = False
        # legal actions
        self.legal_actions = []
    
    def __setattr__(self, name, value):
        if name not in ['seat_wind', 'prevalent_wind', 'dealer', 'hand', 'packs', 'packs_details',
                'discard', 'shown_tile_cnt', 'tile_wall', 'curr_state_str', 'curr_tile',
                'curr_tile_from', 'wall_last', 'is_about_kong', 'legal_actions']:
            raise AttributeError(f"Cannot set attribute '{name}'")
        return super().__setattr__(name, value)
    
    def __getattribute__(self, name):
        if name not in ['seat_wind', 'prevalent_wind', 'dealer', 'hand', 'packs', 'packs_details',
                'discard', 'shown_tile_cnt', 'tile_wall', 'curr_state_str', 'curr_tile',
                'curr_tile_from', 'wall_last', 'is_about_kong', 'legal_actions', 'update_', '_check_mahjong', "_binary", 'get_feature']:
            raise AttributeError(f"Attribute '{name}' not found")
        return super().__getattribute__(name)

    def update_(self, request: str):
        """
        更新状态
        """
        t = request.split()
        if t[0] == '0': # 风圈
            self.seat_wind = int(t[1])
            self.prevalent_wind = int(t[2])
            self.dealer = (0 - self.seat_wind) % 4
            return
        
        if t[0] == '1': # 发牌
            self.hand = t[5:]
            self.tile_wall = [21] * 4
            return
        
        if t[0] == '2': # 自己摸牌
            # 状态
            self.curr_state_str = 'DRAW'
            self.curr_tile = t[1]
            self.curr_tile_from = 0
            # 容器
            self.tile_wall[0] -= 1
            # 状态
            self.wall_last = self.tile_wall[1] == 0
            self.legal_actions = []
            if self._check_mahjong(self.curr_tile, isSelfDrawn=True, isAboutKong=self.is_about_kong):
                self.legal_actions.append('HU')
            self.is_about_kong = False
            # 容器
            self.hand.append(self.curr_tile)
        
            for t in set(self.hand):
                self.legal_actions.append(f'PLAY {t}')
                if self.hand.count(t)==4 and not self.wall_last and self.tile_wall[0] > 0:
                    self.legal_actions.append(f'GANG {t}')
            if not self.wall_last and self.tile_wall[0] > 0:
                for pack_type, t , _ in self.packs[0]:
                    if pack_type == 'PENG' and t in self.hand:
                        self.legal_actions.append(f'BUGANG {t}')
            return
        
        p = (int(t[1]) - self.seat_wind) % 4
        
        if t[2] == 'DRAW':
            # 状态
            self.curr_state_str = 'DRAW'
            self.curr_tile = None
            self.curr_tile_from = p
            # 牌墙
            self.tile_wall[p] -= 1
            # 状态
            self.wall_last = self.tile_wall[(p + 1) % 4] == 0
            self.is_about_kong = False
            self.legal_actions = []
            return
        
        if t[2] == 'PLAY':
            # 状态
            self.curr_state_str = 'PLAY'
            self.curr_tile = t[3]
            self.curr_tile_from = p
            self.wall_last = self.tile_wall[(p + 1) % 4] == 0
            self.is_about_kong = False
            self.legal_actions = []
            # 容器
            self.shown_tile_cnt[self.curr_tile] += 1
            self.discard[p].append(self.curr_tile)
            if p == 0:
                self.hand.remove(self.curr_tile)
                return
            # Available: Hu/Gang/Peng/Chi/Pass
            if self._check_mahjong(self.curr_tile, isSelfDrawn=False, isAboutKong=False):
                self.legal_actions.append('HU')
            if not self.wall_last:
                if self.hand.count(self.curr_tile) >= 2:
                    self.legal_actions.append('PENG')
                    if self.hand.count(self.curr_tile) == 3 and self.tile_wall[0] > 0:
                        self.legal_actions.append('GANG')
                color = self.curr_tile[0]
                if p == 3 and color in 'WTB':
                    num = int(self.curr_tile[1])
                    tmp = []
                    for i in range(-2, 3): 
                        tmp.append(color + str(num + i))
                    if tmp[0] in self.hand and tmp[1] in self.hand:
                        self.legal_actions.append(f'CHI {tmp[1]}')
                    if tmp[1] in self.hand and tmp[3] in self.hand:
                        self.legal_actions.append(f'CHI {tmp[2]}')
                    if tmp[3] in self.hand and tmp[4] in self.hand:
                        self.legal_actions.append(f'CHI {tmp[3]}')
            self.legal_actions.append('PASS')
            return 
        
        if t[2] == 'CHI':
            # 状态
            self.curr_state_str = 'CHI' 
            assert self.curr_tile_from == (p-1) % 4, f'{p} CHI from wrong player {self.curr_tile_from}!'
            # 容器
            tile = t[3]
            color = tile[0]
            num = int(tile[1])
            self.packs[p].append(('CHI', tile, int(self.curr_tile[1]) - num + 2))
            self.packs_details[p].append(self.packs[p][-1])

            self.shown_tile_cnt[self.curr_tile] -= 1
            for i in range(-1, 2):
                self.shown_tile_cnt[color + str(num + i)] += 1
            # 状态
            self.wall_last = self.tile_wall[(p + 1) % 4] == 0
            self.is_about_kong = False
            self.legal_actions = []
            if p == 0:
                # Available: Play
                self.hand.append(self.curr_tile)
                for i in range(-1, 2):
                    self.hand.remove(color + str(num + i))
                for tile in set(self.hand):
                    self.legal_actions.append(f'PLAY {tile}')
            return
        
        if t[2] == 'UNCHI':
            # 状态
            self.curr_state_str = 'PLAY'
            # 容器
            tile = t[3]
            color = tile[0]
            num = int(tile[1])
            self.packs[p].pop()
            self.packs_details[p].pop()
            
            self.shown_tile_cnt[self.curr_tile] += 1
            for i in range(-1, 2):
                self.shown_tile_cnt[color + str(num + i)] -= 1
            if p == 0:
                for i in range(-1, 2):
                    self.hand.append(color + str(num + i))
                self.hand.remove(self.curr_tile)
            # 状态
            self.wall_last = self.tile_wall[(self.curr_tile_from + 1) % 4] == 0
            self.is_about_kong = False
            self.legal_actions = []
            return
        
        if t[2] == 'PENG':
            # 状态
            self.curr_state_str = 'PENG'
            # 容器
            self.packs[p].append(('PENG', self.curr_tile, (p - self.curr_tile_from) % 4))
            self.packs_details[p].append(self.packs[p][-1])
            self.shown_tile_cnt[self.curr_tile] += 2
            # 状态
            self.wall_last = self.tile_wall[(p + 1) % 4] == 0
            self.is_about_kong = False
            self.legal_actions = []
            if p == 0:
                for i in range(2):
                    self.hand.remove(self.curr_tile)
                for tile in set(self.hand):
                    self.legal_actions.append(f'PLAY {tile}')
            return
            
        if t[2] == 'UNPENG':
            # 状态
            self.curr_state_str = 'PLAY'
            # 容器
            self.packs[p].pop()
            self.packs_details[p].pop()
            self.shown_tile_cnt[self.curr_tile] -= 2
            if p == 0:
                for i in range(2):
                    self.hand.append(self.curr_tile)
            # 状态
            self.wall_last = self.tile_wall[(self.curr_tile_from + 1) % 4] == 0
            self.is_about_kong = False
            self.legal_actions = []
            return
        
        if t[2] == 'GANG':
            # 状态
            self.curr_state_str = 'GANG'
            # 容器
            self.packs[p].append(('GANG', self.curr_tile, (p - self.curr_tile_from) % 4))
            self.packs_details[p].append(self.packs[p][-1])
            self.shown_tile_cnt[self.curr_tile] += 3
            # 状态
            self.wall_last = self.tile_wall[(p + 1) % 4] == 0
            self.is_about_kong = False
            self.legal_actions = []
            if p == 0:
                for i in range(3):
                    self.hand.remove(self.curr_tile)
                self.is_about_kong = True
            return
        
        if t[2] == 'ANGANG':
            # 状态
            self.curr_state_str = 'ANGANG'
            # 容器
            tile = None if p != 0 else t[3]
            self.packs[p].append(('GANG', tile, 0))
            self.packs_details[p].append(("ANGANG", tile, 0))
            # 状态
            self.wall_last = self.tile_wall[(p + 1) % 4] == 0
            self.is_about_kong = False
            self.legal_actions = []
            if p == 0:
                self.is_about_kong = True
                for i in range(4):
                    self.hand.remove(tile)
            return
        
        if t[2] == 'BUGANG':
            # 状态
            self.curr_state_str = 'BUGANG'
            self.curr_tile = t[3]
            self.curr_tile_from = p
            # 容器
            tile = t[3]
            for i in range(len(self.packs[p])):
                if tile == self.packs[p][i][1]:
                    self.packs[p][i] = ('GANG', tile, self.packs[p][i][2])
            for i in range(len(self.packs_details[p])):
                if tile == self.packs_details[p][i][1]:
                    self.packs_details[p][i] = ('BUGANG', tile, self.packs_details[p][i][2])
            self.shown_tile_cnt[tile] += 1
            # 状态
            self.wall_last = self.tile_wall[(p + 1) % 4] == 0
            self.is_about_kong = False
            self.legal_actions = []
            if p == 0:
                self.hand.remove(tile)
                self.is_about_kong= True
            else:
                if self._check_mahjong(tile, isSelfDrawn=False, isAboutKong=True):
                    self.legal_actions.append('HU')
                self.legal_actions.append('PASS')
            return
        
        raise NotImplementedError('Unknown request %s!' % request)
    
    def _check_mahjong(self, winTile, isSelfDrawn=False, isAboutKong=False):
        try:
            fans = MahjongFanCalculator(
                pack=tuple(self.packs[0]),
                hand=tuple(self.hand),
                winTile=winTile,
                flowerCount=0,
                isSelfDrawn=isSelfDrawn,
                is4thTile=self.shown_tile_cnt[winTile] == 4,
                isAboutKong=isAboutKong,
                isWallLast=self.wall_last,
                seatWind=self.seat_wind,
                prevalentWind=self.prevalent_wind,
                verbose=True
            )
            fanCnt = 0
            for fanPoint, cnt, fanName, fanNameEn in fans:
                fanCnt += fanPoint * cnt
            if fanCnt < 8: raise Exception('Not Enough Fans')
        except:
            return False
        return True
    
    @staticmethod
    def _binary(num: int) -> list[int]:
        ret = []
        while True:
            ret.append(num % 2)
            num //= 2
            if num == 0:
                break
        return ret

    def get_feature(self):
        """
        0: 牌编码 5
        1: 12 (风 4, 圈 4, dealer 4) 
        2：20  手牌数量*4 + 手牌
        3. 12  公共牌
        4. 80  副露 (吃4碰4暗杠4补杠4杠4) * 4
        5. 32  弃牌 4*4 + last4弃牌 4*4
        6. 20  牌墙
        7. 11  状态 (弃 补杠 进 wall_last is_about_kong)
        8. 8   legal actions
        """
        # 牌编码
        fea_tile_code = np.zeros((5, len(IDX2TILE)), dtype=np.int8)
        fea_tile_code[0, :9] = 1
        fea_tile_code[1, 9:18] = 1
        fea_tile_code[2, 18:27] = 1
        fea_tile_code[3, 27:31] = 1
        fea_tile_code[4, 31:34] = 1

        # 风圈
        fea_wind = np.zeros((4*3, len(IDX2TILE)), dtype=np.int8)
        fea_wind[:4, TILE2IDX[f'F{self.seat_wind + 1}']] = 1
        fea_wind[4:8, TILE2IDX[f'F{self.prevalent_wind + 1}']] = 1
        fea_wind[8+self.dealer, :] = 1
        
        # 手牌
        fea_hand_tiles = np.zeros((4*4+4, len(IDX2TILE)), dtype=np.int8)
        num_hand_tiles = [14 - 3*len(self.packs[i]) for i in range(4)]
        for p in range(4):
            num_bin = self._binary(num_hand_tiles[p])
            for i, b in enumerate(num_bin):
                fea_hand_tiles[p * 4 + i, :] = b
        for t, c in Counter(self.hand).items():
            if c > 0:
                fea_hand_tiles[16:16+c, TILE2IDX[t]] = 1
        
        # 公共牌
        shown_tile_cnt_self_view: dict[str, int] = {t: c for t, c in self.shown_tile_cnt.items()}
        for pack_type, tile, _ in self.packs_details[0]:
            if pack_type == 'ANGANG':
                shown_tile_cnt_self_view[tile] = 4
        for tile in self.hand:
            shown_tile_cnt_self_view[tile] += 1
        unshown_tile_cnt_self_view = {t: ALL_TILES[i] - shown_tile_cnt_self_view[t] for i, t in enumerate(IDX2TILE)}
        unshown_angang_tiles = {t for t in unshown_tile_cnt_self_view if unshown_tile_cnt_self_view[t] == 4}
        # public
        fea_public_tiles = np.zeros((4 * 3, len(IDX2TILE)), dtype=np.int8)
        for t, c in self.shown_tile_cnt.items():
            if c > 0:
                fea_public_tiles[:c, TILE2IDX[t]] = 1
        for t, c in shown_tile_cnt_self_view.items():
            if c > 0:
                fea_public_tiles[4:4+c, TILE2IDX[t]] = 1
        for t, c in unshown_tile_cnt_self_view.items():
            if c > 0:
                fea_public_tiles[8:8+c, TILE2IDX[t]] = 1
        
        # 副露
        fea_fulu_tiles = np.zeros((4 * 5 * 4, len(IDX2TILE)), dtype=np.int8)
        for p in range(4):
            tiles_chi = defaultdict(int)
            for pack_type, tile, _ in self.packs_details[p]:
                if pack_type == 'CHI':
                    tiles_chi[tile] += 1
                elif pack_type == 'PENG':
                    fea_fulu_tiles[p * 20 + 4: p * 20 + 4 + 3, TILE2IDX[tile]] = 1
                elif pack_type == 'ANGANG':
                    if p == 0:
                        fea_fulu_tiles[p * 20 + 8: p * 20 + 8 + 4, TILE2IDX[tile]] = 1
                    else:
                        for t in unshown_angang_tiles:
                            fea_fulu_tiles[p * 20 + 8: p * 20 + 8 + 4, TILE2IDX[t]] = 1
                elif pack_type == 'BUGANG':
                    fea_fulu_tiles[p * 20 + 12: p * 20 + 12 + 4, TILE2IDX[tile]] = 1
                elif pack_type == 'GANG':
                    fea_fulu_tiles[p * 20 + 16: p * 20 + 16 + 4, TILE2IDX[tile]] = 1
            for tile, cnt in tiles_chi.items():
                if cnt > 0:
                    fea_fulu_tiles[p * 20: p * 20 + cnt, TILE2IDX[tile]] = 1
        
        # 弃牌
        fea_discard_tiles = np.zeros((8 * 4, len(IDX2TILE)), dtype=np.int8)
        for p in range(4):
            all_discards = Counter(self.discard[p])
            for tile, cnt in all_discards.items():
                if cnt > 0:
                    fea_discard_tiles[p * 8: p * 8 + cnt, TILE2IDX[tile]] = 1
            # last 4 discard
            for i, tile in enumerate(reversed(self.discard[p])):
                if i >= 4:
                    break
                fea_discard_tiles[p* 8 + 4 + i, TILE2IDX[tile]] = 1
        
        # 牌墙
        fea_wall = np.zeros((5 * 4, len(IDX2TILE)), dtype=np.int8)
        for p in range(4):
            wall_bin = self._binary(self.tile_wall[p])
            for i, b in enumerate(wall_bin):
                fea_wall[p * 5 + i, :] = b
        
        # 状态
        fea_state = np.zeros((4+1+4+1+1, len(IDX2TILE)), dtype=np.int8) # 弃 进 补杠 wall_last is_about_kong
        assert self.curr_state_str in ['PLAY', 'BUGANG', 'CHI', 'PENG', 'DRAW']
        if self.curr_state_str in ['PLAY', 'BUGANG']:
            fea_state[self.curr_tile_from, TILE2IDX[self.curr_tile]] = 1
            if self.curr_state_str == 'BUGANG':
                fea_state[4, TILE2IDX[self.curr_tile]] = 1
        else:
            fea_state[5+self.curr_tile_from, TILE2IDX[self.curr_tile]] = 1
        if self.wall_last:
            fea_state[10, :] = 1
        if self.is_about_kong:
            fea_state[11, :] = 1

        # legal actions
        assert len(self.legal_actions) > 1
        fea_legal_actions = np.zeros((8, len(IDX2TILE)), dtype=np.int8)
        for action in self.legal_actions:
            idx = ACTION2IDX[action]
            if idx < 34:
                fea_legal_actions[0, idx] = 1
            elif 34 <= idx < 68:
                fea_legal_actions[1, idx - 34] = 1
            elif 68 <= idx < 102:
                fea_legal_actions[2, idx - 68] = 1
            elif 102 <= idx < 136:
                fea_legal_actions[3, idx - 102] = 1
            elif idx == 136:
                fea_legal_actions[4, TILE2IDX[self.curr_tile]] = 1
            elif idx == 137:
                fea_legal_actions[5, TILE2IDX[self.curr_tile]] = 1
            elif idx == 138:
                fea_legal_actions[6, :] = 1
            elif idx == 139:
                fea_legal_actions[7, :] = 1
            else:
                raise ValueError(f"Unknown action index {idx} for action {action}")


        feature = np.concatenate([fea_tile_code, 
                                  fea_wind, 
                                  fea_hand_tiles, 
                                  fea_public_tiles, 
                                  fea_fulu_tiles, 
                                  fea_discard_tiles, 
                                  fea_wall, 
                                  fea_state, 
                                  fea_legal_actions], axis=0, dtype=np.int8)
        
        legal_actions = np.zeros(len(IDX2ACTION), dtype='bool')
        for action in self.legal_actions:
            idx = ACTION2IDX[action]
            legal_actions[idx] = True
        
        return {"feature": feature, 'action_mask': legal_actions}


class RandomAgent:
    def __init__(self, get_feature=False):
        self.state = State()
        self.angang: str = None
        self.get_feature = get_feature
    
    def reset(self):
        self.state = State()
        self.angang = None

    def predict(self, request: str) -> str:
        processed_requests = []
        t = request.split()
        if t[0] == "3":
            p = int(t[1])
            if t[2] == "GANG" and self.state.curr_state_str == 'DRAW':
                if p == self.state.seat_wind:
                    processed_requests.append(f"3 {p} ANGANG {self.angang}")
                else:
                    processed_requests.append(f"3 {p} ANGANG None")
            elif t[2] == "PENG":
                processed_requests.append(f"3 {p} PENG")
                processed_requests.append(f"3 {p} PLAY {t[3]}")
            elif t[2] == "CHI":
                processed_requests.append(f"3 {p} CHI {t[3]}")
                processed_requests.append(f"3 {p} PLAY {t[4]}")
            else:
                processed_requests.append(request)
        else:
            processed_requests.append(request)
        
        for req in processed_requests:
            self.state.update_(req)
        
        if len(self.state.legal_actions) == 0:
            return 'PASS'
        
        if len(self.state.legal_actions) > 1 and self.get_feature:
            fe = self.state.get_feature()
        
        action = random.choice(self.state.legal_actions)
        if action.startswith("GANG") and action != "GANG":
            self.angang = action.split()[1]
            return action
        elif action.startswith("PENG"):
            self.state.update_(f"3 {self.state.seat_wind} PENG")
            if len(self.state.legal_actions) > 1 and self.get_feature:
                fe = self.state.get_feature()
            played_action = random.choice(self.state.legal_actions)
            played_tile = played_action.split()[1]
            self.state.update_(f"3 {self.state.seat_wind} UNPENG")
            return f"{action} {played_tile}"
        elif action.startswith("CHI"):
            self.state.update_(f"3 {self.state.seat_wind} CHI {action.split()[1]}")
            if len(self.state.legal_actions) > 1 and self.get_feature:
                fe = self.state.get_feature()
            played_action = random.choice(self.state.legal_actions)
            played_tile = played_action.split()[1]
            self.state.update_(f"3 {self.state.seat_wind} UNCHI {action.split()[1]}")
            return f"{action} {played_tile}"
        return action        
    
    def response(self, request: str, sample: bool = False) -> tuple[str, None]:
        action = self.predict(request)
        return action, None


import torch
torch.set_num_threads(1)

import torch.special as special
import torch.nn as nn
import torch.distributions as torchd
import torch.utils.checkpoint as torchckpt

# preprocess function
def identity(x):
    return x

def symlog(x):
    return torch.sign(x) * torch.log(torch.abs(x) + 1.0)

def symexp(x):
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1.0)


# histogram loss with Guassian smoothing
class HLGauss(torchd.Distribution):
    def __init__(
        self,
        logits: torch.Tensor,
        low = -6.0,
        high = 7.0,
        bins = 512,
        trans = symexp
    ):
        super().__init__(validate_args=False)
        self.device = logits.device

        self.logits = logits - torch.logsumexp(logits, -1, keepdim=True)
        self.probs = torch.exp(self.logits)
        
        self.buckets = trans(torch.linspace(low, high, steps=bins+1, device=self.device))
        self.value_clip_low, self.value_clip_high = self.buckets[0] + 1e-5, self.buckets[-1] - 1e-5
        self.bucket_centers = (self.buckets[:-1] + self.buckets[1:])/2
        
        self.sqrt2 = 1.41421356237309504880168 
        
        self.bins = bins+1
        
    @property
    def mean(self) -> torch.Tensor:
        return torch.sum(self.probs * self.bucket_centers, dim=-1)
    
    @property
    def mode(self) -> torch.Tensor:
        return torch.sum(self.probs * self.bucket_centers, dim=-1)
    
    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        value = torch.clip(value, self.value_clip_low, self.value_clip_high)
        below = torch.sum(self.buckets <= value.unsqueeze(-1), dim=-1) - 1
        below = torch.clip(below, 0, self.bins-2)
        width = self.buckets[below+1] - self.buckets[below]
        sigma = 0.75 * width 

        cdf_evals = special.erf( (self.buckets - value.unsqueeze(-1)) / (self.sqrt2 * sigma.unsqueeze(-1)) ) 
        z = cdf_evals[..., -1] - cdf_evals[..., 0] 
        bin_probs = cdf_evals[..., 1:] - cdf_evals[..., :-1] 
        target_probs = bin_probs / z.unsqueeze(-1)
        return (target_probs * self.logits).sum(-1)       

    def sample(self) -> torch.Tensor:
        index = torchd.Categorical(probs=self.probs).sample()
        return self.bucket_centers[index]


class GroupNormSiLUConv(nn.Module):
    def __init__(self, num_groups: int, num_channels: int, out_channels: int, kernel_size: int, stride: int, padding: int, 
                 groups: int = 1):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups, num_channels)
        self.silu = nn.SiLU()
        self.conv = nn.Conv1d(num_channels, out_channels, kernel_size, stride, padding, groups=groups)
    
    def forward(self, feature):
        return self.conv(self.silu(self.group_norm(feature)))


class GroupNormSiLUDeconv(nn.Module):
    def __init__(self, num_groups: int, num_channels: int, out_channels: int, kernel_size: int, stride: int, padding: int, output_padding: int, 
                 groups: int = 1):
        super().__init__()
        self.group_norm = nn.GroupNorm(num_groups, num_channels)
        self.silu = nn.SiLU()
        self.deconv = nn.ConvTranspose1d(num_channels, out_channels, kernel_size, stride, padding, output_padding, groups=groups)
    
    def forward(self, feature):
        return self.deconv(self.silu(self.group_norm(feature)))


class ConvResBlock(nn.Module):
    def __init__(self, num_groups: int, num_channels: int, out_channels: int, kernel_size: int, stride: int, padding: int,
                 groups: int = 1):
        """ modern architecture for ConvResBlock
        feature -> GSC -> GSC -> output1
        feature -> down_sampling -> output2
        output = output1 + output2
        """
        super().__init__()
        self.gsc1=GroupNormSiLUConv(num_groups, num_channels, out_channels, kernel_size, stride, padding, groups=groups)
        self.gsc2=GroupNormSiLUConv(num_groups, out_channels, out_channels, kernel_size, 1, padding, groups=groups)
        if stride > 1 or num_channels != out_channels:
            self.down_sampling = nn.Conv1d(num_channels, out_channels, kernel_size=1, stride=stride, padding=0, groups=groups)
    
    def forward(self, feature):
        residual = feature
        output = self.gsc2(self.gsc1(feature))
        if hasattr(self, "down_sampling"):
            residual = self.down_sampling(residual)
        return output + residual


class DeconvResBlock(nn.Module):
    def __init__(self, num_groups: int, num_channels: int, out_channels: int, kernel_size: int, stride: int, padding: int, output_padding: int,
                 groups: int = 1):
        """ modern architecture for ConvResBlock
        feature -> GSC -> GSC -> output1
        feature -> down_sampling -> output2
        output = output1 + output2
        """
        super().__init__()
        self.gsc1=GroupNormSiLUDeconv(num_groups, num_channels, out_channels, kernel_size, stride, padding, output_padding, groups=groups)
        self.gsc2=GroupNormSiLUDeconv(num_groups, out_channels, out_channels, kernel_size, 1, padding, 0, groups=groups)
        if stride > 1 or num_channels != out_channels:
            self.up_sampling = nn.ConvTranspose1d(num_channels, out_channels, 
                                                  kernel_size=1, stride=stride, padding=0, output_padding=output_padding, groups=groups)
        self.deconv_skipin = nn.ConvTranspose1d(out_channels, out_channels, kernel_size=1, stride=1, padding=0, output_padding=0, groups=groups)

    def forward(self, feature, skip_in):
        residual = feature
        output = self.gsc2(self.gsc1(feature) + self.deconv_skipin(skip_in))
        if hasattr(self, "up_sampling"):
            residual = self.up_sampling(residual)
        return output + residual


class Pyramid(nn.Module):
    def __init__(self, n: int, m: int, n_channels: int, m_channels: int, num_groups: int, output_padding: int, groups: int = 1, checkpoints = 0):
        """
        checkpoints level can be [0, 1, 2, 3, 4, 5, 6], where 0 means no checkpoints, 6 means full checkpoints.
        In level 6, The cuda memory usage is decreased by 60% while computation time is increased by 30%. 
        """
        super().__init__()
        self.conv_n = nn.ModuleList([ConvResBlock(num_groups, n_channels, n_channels, 3, stride=1, padding=1, groups=groups) for _ in range(n)])
        self.conv_down = ConvResBlock(num_groups, n_channels, m_channels, 3, stride=2, padding=1, groups=groups)
        self.conv_m = nn.ModuleList([ConvResBlock(num_groups, m_channels, m_channels, 3, stride=1, padding=1, groups=groups) for _ in range(m)])

        self.deconv_m = nn.ModuleList([DeconvResBlock(num_groups, m_channels, m_channels, 3, 1, 1, output_padding=0, groups=groups) for _ in range(m)])
        self.deconv_up = DeconvResBlock(num_groups, m_channels, n_channels, 3, 2, 1, output_padding=output_padding, groups=groups)
        self.deconv_n = nn.ModuleList([DeconvResBlock(num_groups, n_channels, n_channels, 3, 1, 1, output_padding=0, groups=groups) for _ in range(n)])

        self.checkpoints = checkpoints
    
    def forward(self, input: torch.Tensor):  # shape(B, C, L)
        # conv n
        skip_out_n = []
        for conv_n in self.conv_n:
            skip_out_n.append(input)
            input = conv_n(input) if self.checkpoints < 1 else torchckpt.checkpoint(conv_n, input, use_reentrant=False)
        # conv down
        skip_out_down = input
        input = self.conv_down(input) if self.checkpoints < 2 else torchckpt.checkpoint(self.conv_down, input, use_reentrant=False)
        # conv m
        skip_out_m = []
        for conv_m in self.conv_m:
            skip_out_m.append(input)
            input = conv_m(input) if self.checkpoints < 3 else torchckpt.checkpoint(conv_m, input, use_reentrant=False)
        # deconv m
        for i, deconv_m in enumerate(self.deconv_m):
            skip_in = skip_out_m[-i-1]
            input = deconv_m(input, skip_in) if self.checkpoints < 4 else torchckpt.checkpoint(deconv_m, input, skip_in, use_reentrant=False)
        # deconv up
        skip_in = skip_out_down
        input = self.deconv_up(input, skip_in) if self.checkpoints < 5 else torchckpt.checkpoint(self.deconv_up, input, skip_in, use_reentrant=False)
        # deconv n
        for i, deconv_n in enumerate(self.deconv_n):
            skip_in = skip_out_n[-i-1]
            input = deconv_n(input, skip_in) if self.checkpoints < 6 else torchckpt.checkpoint(deconv_n, input, skip_in, use_reentrant=False)
        return input


class ValueHead(nn.Module):
    def __init__(self, n_channels: int, m_channels: int, num_groups: int, out_channels: int, length: int,
                 checkpoints = 0):
        super().__init__()

        self.pyramid = Pyramid(1, 0, n_channels, m_channels, num_groups, 
                               output_padding = 1 if length % 2 == 0 else 0, checkpoints = checkpoints)
        self.after_gsc = GroupNormSiLUDeconv(num_groups, n_channels, out_channels, 3, 1, 1, output_padding=0)
        
        self.out_layernorm = nn.LayerNorm(out_channels*length)
        self.out_silu = nn.SiLU()
        self.out_linear = nn.Linear(out_channels*length, 512, bias=False)
    
    def forward(self, feature: torch.Tensor):
        bs_size = feature.shape[:-2]
        out_feature = self.after_gsc(self.pyramid(feature)).view(*bs_size, -1)
        out_logits = self.out_linear(self.out_silu(self.out_layernorm(out_feature)))
        return HLGauss(out_logits, low=-6, high=7, bins=512, trans=symexp)

    
class PolicyHead(nn.Module):
    def __init__(self, n_channels: int, m_channels: int, num_groups: int, out_channels: int, length: int, num_actions: int, 
                 checkpoints = 0):
        super().__init__()
        self.pyramid = Pyramid(1, 0, n_channels, m_channels, num_groups, 
                               output_padding = 1 if length % 2 == 0 else 0, checkpoints = checkpoints)
        self.after_gsc = GroupNormSiLUDeconv(num_groups, n_channels, out_channels, 3, 1, 1, output_padding=0)

        self.out_layernorm = nn.LayerNorm(out_channels*length)
        self.out_silu = nn.SiLU()
        self.out_linear = nn.Linear(out_channels*length, num_actions, bias=False)
    
    def forward(self, feature: torch.Tensor):
        bs_size = feature.shape[:-2]
        out_feature = self.after_gsc(self.pyramid(feature)).view(*bs_size, -1)
        out_logits = self.out_linear(self.out_silu(self.out_layernorm(out_feature)))
        return out_logits


from rl_essential.base import Model

class Unet4Maj(Model):
    def __init__(self, 
                 in_length: int = 34, in_channels: int = 200,  # input shape 
                 n: int = 2, m: int = 1, n_channels: int = 192, m_channels: int = 256, num_groups: int = 8,  # network hyperparameters
                 out_channels: int = 192, num_actions: int = 140, 
                 checkpoints = 0):  # output shape
        super().__init__()
        self.pre_conv = nn.Conv1d(in_channels, n_channels, kernel_size=3, stride=1, padding=1)
        self.backbone = Pyramid(n, m, n_channels, m_channels, num_groups, output_padding = 1 if in_length % 2 == 0 else 0, checkpoints=checkpoints)
        self.policy_head = PolicyHead(n_channels, m_channels, num_groups, out_channels, in_length, num_actions, checkpoints=checkpoints)
        self.value_head = ValueHead(n_channels, m_channels, num_groups, out_channels, in_length, checkpoints=checkpoints)
       
    def _get_masked_logits(self, logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        _mean_logits = torch.sum(logits*mask, dim=-1, keepdim=True) / torch.sum(mask, dim=-1, keepdim=True)
        logits[~mask] = -torch.inf
        return logits - _mean_logits
    
    def get_policy(self, feature: dict[str, torch.Tensor])-> torchd.Categorical:
        backbone = self.backbone(self.pre_conv(feature['feature']))
        logits = self.policy_head(backbone)
        return torchd.Categorical(logits=self._get_masked_logits(logits, feature['action_mask']))
    
    def get_policy_value(self, feature: dict[str, torch.Tensor]) -> tuple[torchd.Categorical, HLGauss]:
        backbone = self.backbone(self.pre_conv(feature['feature']))
        logits = self.policy_head(backbone)
        policy = torchd.Categorical(logits=self._get_masked_logits(logits, feature['action_mask']))
        value = self.value_head(backbone)
        return policy, value
    
    def forward(self,  feature: dict[str, torch.Tensor]) -> tuple[torch.Tensor, HLGauss]:
        backbone = self.backbone(self.pre_conv(feature['feature']))
        logits = self.policy_head(backbone)
        logits = self._get_masked_logits(logits, feature['action_mask'])
        value = self.value_head(backbone)
        return logits, value
    

class Agent:
    def __init__(self):
        self.state = State()
        self.angang = None

        self.model = Unet4Maj()
        self.model.eval()
    
    def reset(self):
        self.state = State()
        self.angang = None
     
    def get_action(self, sample: bool = False) -> tuple[str, list[dict]]:
        if len(self.state.legal_actions) > 1:
            feature = self.state.get_feature()
            feature_tensor = {
                "feature": torch.from_numpy(feature['feature']).unsqueeze(0).float(),
                "action_mask": torch.from_numpy(feature['action_mask']).unsqueeze(0)
            }
            with torch.no_grad():
                policy, value = self.model.get_policy_value(feature_tensor)
                action_idx = policy.sample() if sample else policy.mode
                log_prob = policy.log_prob(action_idx)
                ret_info = {
                    "feature": feature,
                    "action": action_idx.item(),
                    "behavior_log_prob": log_prob.item(),
                    "value": value.mean[0].numpy(),
                }
                action = IDX2ACTION[action_idx.item()]
        else:
            ret_info = {}
            action = self.state.legal_actions[0]
        return action, [ret_info]


    def response(self, request: str, sample: bool = False) -> str:
        processed_requests = []
        t = request.split()
        if t[0] == "3":
            p = int(t[1])
            if t[2] == "GANG" and self.state.curr_state_str == 'DRAW':
                if p == self.state.seat_wind:
                    processed_requests.append(f"3 {p} ANGANG {self.angang}")
                else:
                    processed_requests.append(f"3 {p} ANGANG None")
            elif t[2] == "PENG":
                processed_requests.append(f"3 {p} PENG")
                processed_requests.append(f"3 {p} PLAY {t[3]}")
            elif t[2] == "CHI":
                processed_requests.append(f"3 {p} CHI {t[3]}")
                processed_requests.append(f"3 {p} PLAY {t[4]}")
            else:
                processed_requests.append(request)
        else:
            processed_requests.append(request)
        
        for req in processed_requests:
            self.state.update_(req)
        
        if len(self.state.legal_actions) == 0:
            return 'PASS', [{}]
        
        action, ret_infos = self.get_action(sample=sample)
            
        if action.startswith("GANG") and action != "GANG":
            self.angang = action.split()[1]
            return action, ret_infos
        
        elif action.startswith("PENG"):
            self.state.update_(f"3 {self.state.seat_wind} PENG")
            
            played_action, played_ret_infos = self.get_action(sample=sample)
            ret_infos.extend(played_ret_infos)

            played_tile = played_action.split()[1]
            self.state.update_(f"3 {self.state.seat_wind} UNPENG")
            return f"{action} {played_tile}", ret_infos
        
        elif action.startswith("CHI"):
            self.state.update_(f"3 {self.state.seat_wind} CHI {action.split()[1]}")
            
            played_action, played_ret_infos = self.get_action(sample=sample)
            ret_infos.extend(played_ret_infos)
            
            played_tile = played_action.split()[1]
            self.state.update_(f"3 {self.state.seat_wind} UNCHI {action.split()[1]}")
            return f"{action} {played_tile}", ret_infos
        
        return action, ret_infos        