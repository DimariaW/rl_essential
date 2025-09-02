
import math
from rich import box
from rich import print as rprint
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


class ChineseStandardMahjongTextViewer:
    '''
    {action = INIT, quan = 0..3}
    {action = DEAL, hand, tileCnt}
    {action = BUHUA, player, tile, tileCnt}
    {action = DRAW, player, tile, tileCnt}
    {action = PLAY, player, tile, tileCnt}
    {action = CHI, player, tile, tileCHI, tileCnt}
    {action = PENG, player, tile, tileCnt}
    {action = GANG, player, tile, tileCnt}
    {action = BUGANG, player, tile, tileCnt}
    {action = HU, player, fan = [{name, cnt, value}], fanCnt, score}
    {action = HUANG, tileCnt}
    {action = WA, player, score}
    '''
    
    def __init__(self, duplicate = True):
        self.duplicate = duplicate
        r = lambda s: Text(s, style = 'red')
        g = lambda s: Text(s, style = 'green')
        b = lambda s: Text(s, style = 'blue')
        draw = dict(
            J1 = r('\n中 \n'),
            J2 = g('\n發 \n'),
            J3 = b('╔═╗\n║ ║\n╚═╝'),
            T1 = r('\n | \n'),
            T2 = g(' | \n\n | '),
            T3 = g(' | \n\n| |'),
            T4 = g('| |\n\n| |'),
            T5 = g('| |\n') + r(' | ') + g('\n| |'),
            T6 = g('|||\n\n|||'),
            T7 = r(' | ') + g('\n|||\n|||'),
            T8 = g('|Ʌ|\n\n|V|'),
            T9 = g('|') + r('|') + g('|\n|') + r('|') + g('|\n|') + r('|') + g('|'),
            B1 = r('\n ● \n'),
            B2 = g(' ● ') + b('\n\n ● '),
            B3 = g('●  \n') + r(' ● \n') + b('  ●'),
            B4 = g('●') + b(' ●\n\n● ') + g('●'),
            B5 = g('●') + b(' ●\n ') + r('●') + b(' \n● ') + g('●'),
            B6 = g('● ●') + r('\n● ●\n● ●'),
            B7 = g('●●●') + r('\n● ●\n● ●'),
            B8 = b('●●●\n●●●\n●●'),
            B9 = b('●●●') + r('\n●●●') + g('\n●●●')
        )
        for i in range(4): draw['F%d' % (i + 1)] = b('\n%s \n' % '東南西北'[i])
        for i in range(4): draw['H%d' % (i + 1)] = r('\n%s \n' % '春夏秋冬'[i])
        for i in range(4): draw['H%d' % (i + 5)] = b('\n%s \n' % '梅蘭竹菊'[i])
        for i in range(9): draw['W%d' % (i + 1)] = b('一二三四五六七八九'[i]) + r('\n\n 萬')
        draw['back'] = Text('   \n   \n   ', style = 'on green')
        self.draw = draw
        self.wind = ['East', 'South', 'West', 'North']
    
    def reset(self, initdata = None):
        self.round = -1
        self.player = -1
        self.tile = None
        self.score = None
        self.hands = None
        self.fan = None
        self.discards = [[] for i in range(4)]
    
    def render(self, displays, bootstrap = True):
        if not displays: return
        # Recover state
        for display in displays:
            self.round += 1
            if display['action'] == 'INIT':
                self.prevalentWind = display['quan']
            elif display['action'] == 'DEAL':
                self.tileCnt = display['tileCnt']
                self.hands = [[x for x in hand if not x.startswith('H')] for hand in display['hand']]
                self.flowers = [[x for x in hand if x.startswith('H')] for hand in display['hand']]
                self.packs = [[] for i in range(4)]
            elif display['action'] == 'BUHUA':
                self.tileCnt = display['tileCnt']
                self.player = display['player']
                tile = display['tile']
                self.msg = 'BUHUA ' + tile
                self.flowers[self.player].append(tile)
            elif display['action'] == 'DRAW':
                self.tileCnt = display['tileCnt']
                if self.tile and not self.msg.startswith('BUGANG'): self.discards[self.player].append(self.tile)
                self.player = display['player']
                self.tile = display['tile']
                self.msg = 'DRAW ' + self.tile
            elif display['action'] == 'PLAY':
                self.tileCnt = display['tileCnt']
                self.hands[self.player].append(self.tile)
                self.player = display['player']
                self.tile = display['tile']
                self.hands[self.player].remove(self.tile)
                self.msg = 'PLAY ' + self.tile
            elif display['action'] == 'CHI':
                self.tileCnt = display['tileCnt']
                self.player = display['player']
                tileChow = display['tileCHI']
                color = tileChow[0]
                num = int(tileChow[1])
                for i in range(-1, 2):
                    tile = color + str((num + i))
                    if tile != self.tile: self.hands[self.player].remove(tile)
                    self.packs[self.player].append(tile)
                self.msg = 'CHI ' + self.tile
                self.tile = display['tile']
                self.hands[self.player].remove(self.tile)
                self.msg += '\nPLAY ' + self.tile
            elif display['action'] == 'PENG':
                self.tileCnt = display['tileCnt']
                self.player = display['player']
                for i in range(2): self.hands[self.player].remove(self.tile)
                for i in range(3): self.packs[self.player].append(self.tile)
                self.msg = 'PENG ' + self.tile
                self.tile = display['tile']
                self.hands[self.player].remove(self.tile)
                self.msg += '\nPLAY ' + self.tile
            elif display['action'] == 'GANG':
                self.tileCnt = display['tileCnt']
                player = display['player']
                tile = display['tile']
                self.hands[player].append(self.tile)
                for i in range(4): self.hands[player].remove(tile)
                if player == self.player:
                    # in secret
                    self.packs[player].extend(['back', 'back', tile, 'back'])
                else:
                    for i in range(4): self.packs[player].append(tile)
                self.player = player
                self.msg = 'GANG ' + tile
                self.tile = None
            elif display['action'] == 'BUGANG':
                self.tileCnt = display['tileCnt']
                player = display['player']
                tile = display['tile']
                self.hands[self.player].append(self.tile)
                self.hands[player].remove(tile)
                self.packs[player].insert(self.packs[player].index(tile), tile)
                self.msg = 'BUGANG ' + tile
            elif display['action'] == 'HU':
                self.player = display['player']
                self.fan = display['fan']
                self.fanCnt = display['fanCnt']
                self.score = display['score']
                self.hands[self.player].append(self.tile)
                self.msg = 'HU'
                self.tile = None
            elif display['action'] == 'HUANG':
                self.tileCnt = display['tileCnt']
                self.score = [0, 0, 0, 0]
                if self.tile: self.discards[self.player].append(self.tile)
                self.tile = None
                self.player = -1
            else:
                self.player = display['player']
                self.score = display['score']
                self.msg = display['action']
                self.tile = None
        
        # Render
        if not self.hands:
            # Round 0
            print(self.wind[self.prevalentWind], 'Wind, Round', self.round)
            return
        if self.duplicate:
            print(self.wind[self.prevalentWind], 'Wind, Round', self.round)
        else:
            print(self.wind[self.prevalentWind], 'Wind, Round', self.round, ',', self.tileCnt, 'tiles left.')
        captions = ['\nPlayer %d\n\n%s' % (i + 1, self.wind[i]) for i in range(4)]
        hands = []
        for i in range(4):
            t = Table(show_header = False, box = box.SQUARE, padding = 0)
            t.add_row(*(self.draw[tile] for tile in sorted(self.hands[i])))
            hands.append(t)
        packs = []
        for i in range(4):
            t = Table(show_header = False, box = box.SQUARE, padding = 0)
            t.add_row(*(self.draw[tile] for tile in sorted(self.flowers[i])), *(self.draw[tile] for tile in self.packs[i]))
            packs.append(t)
        tiles = ['' for i in range(4)]
        if self.player >= 0 and self.tile: tiles[self.player] = Panel.fit(self.draw[self.tile], box = box.SQUARE, padding = 0)
        msgs = ['' for i in range(4)]
        if self.duplicate:
            for i in range(4): msgs[i] += '%d tiles left.\n\n' % self.tileCnt[i]
        if self.score:
            for i in range(4): msgs[i] += 'Score: %d\n\n' % self.score[i]
        if self.player >= 0:
            msgs[self.player] += self.msg
        t = Table(show_lines = True, show_header = False, box = box.SQUARE, padding = 0)
        for i in range(4):
            t.add_row(captions[i], hands[i], packs[i], tiles[i], msgs[i])
        rprint(t)
        print('Tiles discarded:')
        t = Table(show_lines = True, show_header = False, box = box.SQUARE, padding = 0)
        for i in range(4):
            t.add_row(*(self.draw[tile] for tile in self.discards[i]))
        rprint(t)
        if self.fan:
            print('Total Fan:', self.fanCnt)
            for fan in self.fan:
                print('%s %d Fan * %d' % (fan['name'], fan['value'], fan['cnt']))


class Error(Exception):
    pass

class ResetNeeded(Error):
    '''
    Raised when user tries to step an environment or an agent after an episode
    has finished.
    '''
    pass

class AlreadyClosed(Error):
    '''
    Raised when user tries to operate an environment or an agent after calling
    close().
    '''
    pass

class AgentsNeeded(Error):
    '''
    Raised when user tries to reset or step an environment before specifying
    agents used.
    '''
    pass

class UnsupportedMode(Error):
    '''
    Raised when user requests a rendering mode not supported by the environment.
    '''
    pass


from collections import defaultdict
from copy import deepcopy
import random
from MahjongGB import MahjongFanCalculator


class Env(object):

    @property
    def player_num(self):
        '''
        Number of players of this game.
        
        Returns:
            A constant indicating number of players needed.
        '''
        raise NotImplementedError

    def init(self, agents):
        '''
        Initialize agents used by this environment.
        
        Parameters:
            agents - A list of botzone.Agent instances.
        '''
        assert isinstance(agents, list), 'Parameter `agents` must be a list!'
        assert len(agents) == self.player_num, '%d agents expected but %d given!' % (self.player_num, len(agents))
        for agent in agents:
            assert issubclass(type(agent), object), 'Parameter `agents` must be a list of botzone.Agent instances!'
        self.agents = agents

    def reset(self, initdata = None):
        '''
        Prepare for a new episode. The env should initialize its internal state
        in this method. In trivial cases where the episode ends at once, return
        scores of each agent.
        Note: this method can be called when last episode has NOT finished, and
        it should do necessary cleanup before preparing for new episode.
        
        Parameters:
            initdata - Data needed to initialize an episode, e.g. some initial
            configuration of the environment.
        
        Returns:
            A tuple contains the score of each agent if the episode ends
            immediately, or None otherwise.
        
        Raises:
            AlreadyClosed - If close() is ever called.
            AgentsNeeded - If init() is never called.
        '''
        raise NotImplementedError

    def step(self):
        '''
        One step of the environment. In this method the env will call some of
        the agents to request a response, and return scores of each agent if
        this episode ends.
        Note: if last episode has finished and step() is mistakenly called
        before reset(), a robust implementation is responsible to check for this
        situation and raise an `ResetNeeded` Error, e.g. by checking some
        internal state which is cleared whenever an episode is finished and is
        reset in reset().
        
        Returns:
            A tuple contains the score of each agent if the episode ends, or
            None otherwise.
        
        Raises:
            AlreadyClosed - If close() is ever called.
            ResetNeeded - If called before reset() when last episode has
            finished.
        '''
        raise NotImplementedError

    def render(self, mode = 'human'):
        '''
        Render current state. This method can be called any time after reset()
        and before close(), rendering states updated by last call of step().
        Note: Even if an episode has finished, render() should still be able to
        render the states by not clearing states needed when episode ends.
        
        Parameters:
            mode - Render mode used. Modes supported should be specified in
            Env.metadata['render.modes'].
        
        Raises:
            AlreadyClosed - If close() is ever called.
            UnsupportedMode - If mode is not supported.
        
        Example:
        
        class MyEnv(Env):
            metadata = {'render.modes': ['human', 'ansi']}
            
            def render(self, mode = 'human'):
                if mode == 'human':
                    ... # render by a popup window
                elif mode == 'ansi':
                    ... # render by printing a terminal-style text
                else:
                    super(MyEnv, self).render(mode)
        '''
        raise UnsupportedMode()

    def close(self):
        '''
        Perform necessary cleanup. This method must be called before program
        exits as soon as Env instance is successfully created. After close() is
        called, calling reset(), step() or render() will always raise an
        AlreadyClosed Error. Multiple calls of close() are possible and should
        not raise Errors.
        Note: this method will NOT call close() of each agent. The user must
        close agents on their own.
        '''
        pass
    
    def seed(self, seed = None):
        '''
        Sets the seed for this env's random number generator. Override this
        method if environment contains no randomness.
        
        Parameters:
            seed - Seed specified.
        '''
        if seed is not None: assert isinstance(seed, int) and seed >= 0, 'Seed must be a non-negative integer or omitted'
        self._seed = seed

    def __enter__(self):
        '''Support with-statement for the environment.'''
        return self

    def __exit__(self, *args):
        '''Support with-statement for the environment.'''
        self.close()
        return False


class ChineseStandardMahjongEnv(Env):
    '''
    Description:
        Mahjong using Chinese Standard Rule.
        Rule: https://wiki.botzone.org.cn/index.php?title=Chinese-Standard-Mahjong/en
        
        Decision order: Four players act simutaneously in each turn.
        Initdata: {
            srand: random seed, integer
            quan: prevalent wind, 0..3 for east/south/west/north
            walltiles: a string represents initial tile wall, each tile split by space
        }
        Request and response:
            See https://wiki.botzone.org.cn/index.php?title=Chinese-Standard-Mahjong/en#Bot_Input_and_Output
        
        Episode Termination:
            Some player makes Mahjong or a draw when tile wall runs out.
        Score:
            Basic score = 8;
            Win by self drawn:
                winner is (Basic score + Fan points) * 3;
                loser is -(Basic score + Fan points);
            Win by ignition:
                winner is Basic score * 3 + Fan points;
                loser of ignition: -(Basic score + Fan points);
                other losers: -Basic score.
            Draw:
                0 for all.
    '''
    
    metadata = {'render.modes': ['ansi']}
    
    def __init__(self, duplicate = True):
        # Initialize configurations, possible viewers and state
        self.agents = None
        self.round = None
        self.closed = False
        self.initdata = {}
        self._seed = None
        self.display = []
        self.viewer = None
        self.duplicate = duplicate
    
    @property
    def player_num(self):
        return 4
    
    def reset(self, initdata = None):
        if self.closed:
            raise AlreadyClosed()
        #if self.agents is None:
        #    raise AgentsNeeded()
        # Initialize each agent
        #for agent in self.agents:
        #    agent.reset()
        # Initialize state for new episode
        self.round = 0
        if not initdata: initdata = {}
        if 'srand' in initdata:
            self.seed(initdata['srand'])
        if self._seed:
            random.seed(self._seed)
        if 'quan' in initdata:
            self.prevalentWind = initdata['quan']
        else:
            self.prevalentWind = random.randint(0, 3)
        if 'walltiles' in initdata:
            self.tileWall = initdata['walltiles'].split()
            assert len(self.tileWall) == 136 if self.duplicate else 144
        else:
            self.tileWall = []
            for j in range(4):
                for i in range(1, 10):
                    self.tileWall.append('W' + str(i))
                    self.tileWall.append('B' + str(i))
                    self.tileWall.append('T' + str(i))
                for i in range(1, 5):
                    self.tileWall.append('F' + str(i))
                for i in range(1, 4):
                    self.tileWall.append('J' + str(i))
            if not self.duplicate:
                for i in range(1, 9):
                    self.tileWall.append('H' + str(i))
            random.shuffle(self.tileWall)
        self.initdata = dict(quan = self.prevalentWind, walltiles = self.tileWall)
        self.display = [dict(quan = self.prevalentWind, action = 'INIT')]
        if self.viewer: self.viewer.reset(self.initdata)
        
        if self.duplicate:
            self.tileWall = [self.tileWall[i * 34 : (i + 1) * 34] for i in range(4)]
        self.shownTiles = defaultdict(int)
        self.state = -1
        self.requests = ['0 %d %d' % (seatWind, self.prevalentWind) for seatWind in range(4)]
    
    def step(self, responses: list[str]):
        if self.closed:
            raise AlreadyClosed()
        if self.round is None:
            raise ResetNeeded()
        
        #responses = [self.agents[i].step(self.requests[i]) for i in range(4)]
        self.round += 1
        
        try:
            for i in range(4):
                # check response format
                if not isinstance(responses[i], str):
                    raise Error(i)
            if self.state == -1:
                # Prepare to deal
                for i in range(4):
                    if responses[i] != 'PASS':
                        raise Error(i)
                self._deal()
            elif self.state == 0:
                # Prepare to draw
                for i in range(4):
                    if responses[i] != 'PASS':
                        raise Error(i)
                self._draw(self.curPlayer)
            elif self.state == 1:
                # Prepare to discard
                for i in range(4):
                    if i != self.curPlayer and responses[i] != 'PASS':
                        raise Error(i)
                response = responses[self.curPlayer].split()
                if response[0] == 'HU':
                    self.shownTiles[self.curTile] += 1
                    return self._checkMahjong(self.curPlayer, isSelfDrawn = True, isAboutKong = self.isAboutKong)
                elif response[0] == 'PLAY':
                    if len(response) != 2: raise Error(self.curPlayer)
                    self._discard(self.curPlayer, response[1])
                elif response[0] == 'GANG' and not self.myWallLast and not self.wallLast:
                    if len(response) != 2: raise Error(self.curPlayer)
                    self._kong(self.curPlayer, response[1])
                elif response[0] == 'BUGANG' and not self.myWallLast and not self.wallLast:
                    if len(response) != 2: raise Error(self.curPlayer)
                    self._promoteKong(self.curPlayer, response[1])
                else:
                    raise Error(self.curPlayer)
                self.isAboutKong = False
            elif self.state == 2:
                # Prepare to CHOW/PUNG/KONG/HU
                if responses[self.curPlayer] != 'PASS': raise Error(self.curPlayer)
                t = [response.split() for response in responses]
                # Priority: HU > PUNG/KONG > CHOW
                for j in range(4):
                    i = (self.curPlayer + j) % 4
                    if responses[i] == 'HU':
                        return self._checkMahjong(i)
                else:
                    for i in range(4):
                        if responses[i] == 'GANG' and self._canDrawTile(i) and not self.wallLast:
                            self._kong(i, self.curTile)
                            break
                        elif t[i][0] == 'PENG' and not self.wallLast and len(t[i]) == 2:
                            self._pung(i, self.curTile, t[i][1])
                            break
                    else:
                        i = (self.curPlayer + 1) % 4
                        if t[i][0] == 'CHI' and not self.wallLast and len(t[i]) == 3:
                            self._chow(i, t[i][1], t[i][2])
                        else:
                            for i in range(4):
                                if responses[i] != 'PASS': raise Error(i)
                            if self.wallLast:
                                # A draw
                                self.display.append(dict(action = 'HUANG', tileCnt = self._tileCnt()))
                                self.round = None
                                return (0, 0, 0, 0), (0, 0, 0, 0), (-1, -1, -1, -1), (-1, -1, -1, -1)
                            # Next player
                            self.curPlayer = (self.curPlayer + 1) % 4
                            self._draw(self.curPlayer)
            elif self.state == 3:
                if responses[self.curPlayer] != 'PASS': raise Error(self.curPlayer)
                for j in range(4):
                    i = (self.curPlayer + j) % 4
                    if responses[i] == 'HU':
                        return self._checkMahjong(i, isAboutKong = True)
                else:
                    for i in range(4):
                        if responses[i] != 'PASS': raise Error(i)
                    self._draw(self.curPlayer)
        except Error as e:
            player = e.args[0]
            score = [10] * 4
            score[player] = -30
            self.round = None
            self.display.append(dict(action = 'WA', player = player, score = score))
            raise
            return tuple(score)
    
    def _drawTile(self, player):
        if self.duplicate:
            return self.tileWall[player].pop()
        return self.tileWall.pop()
    
    def _canDrawTile(self, player):
        if self.duplicate:
            return bool(self.tileWall[player])
        return bool(self.tileWall)
    
    def _tileCnt(self):
        if self.duplicate:
            return [len(h) for h in self.tileWall]
        return len(self.tileWall)
    
    def _deal(self):
        self.hands = []
        self.flowers = []
        self.packs = []
        alls = [[] for i in range(4)]
        for i in range(4):
            hand = []
            flower = []
            while len(hand) < 13:
                tile = self._drawTile(i)
                alls[i].append(tile)
                if tile.startswith('H'): flower.append(tile)
                else: hand.append(tile)
            self.hands.append(hand)
            self.flowers.append(flower)
            self.packs.append([])
        flowerCount = ' '.join(str(len(f)) for f in self.flowers)
        flowerTiles = [f for f in flower for flower in self.flowers]
        self.requests = [' '.join(['1', flowerCount, ' '.join([*f, *flowerTiles])]) for f in self.hands]
        self.state = 0
        self.curPlayer = 0
        self.drawAboutKong = False
        self.display.append(dict(action = 'DEAL', hand = alls, tileCnt = self._tileCnt()))
    
    def _draw(self, player):
        tile = self._drawTile(player)
        self.myWallLast = not self._canDrawTile(player)
        self.wallLast = not self._canDrawTile((player + 1) % 4)
        self.isAboutKong = self.drawAboutKong
        self.drawAboutKong = False
        if tile.startswith('H'):
            self.state = 0
            self.flowers[player].append(tile)
            self.requests = ['3 %d BUHUA %s' % (player, tile)] * 4
            self.display.append(dict(action = 'BUHUA', player = player, tile = tile, tileCnt = self._tileCnt()))
        else:
            self.state = 1
            self.curTile = tile
            self.requests = ['2 %s' % tile if i == player else '3 %d DRAW' % player
                for i in range(4)]
            self.display.append(dict(action = 'DRAW', player = player, tile = tile, tileCnt = self._tileCnt()))
    
    def _discard(self, player, tile):
        self.hands[player].append(self.curTile)
        if tile not in self.hands[player]: raise Error(player)
        self.hands[player].remove(tile)
        self.shownTiles[tile] += 1
        self.curTile = tile
        self.state = 2
        self.requests = ['3 %d PLAY %s' % (player, tile)] * 4
        self.display.append(dict(action = 'PLAY', player = player, tile = tile, tileCnt = self._tileCnt()))
    
    def _kong(self, player, tile):
        self.hands[player].append(self.curTile)
        if self.hands[player].count(tile) < 4: raise Error(player)
        for i in range(4): self.hands[player].remove(tile)
        # offer: 0 for self, 123 for up/oppo/down
        self.packs[player].append(('GANG', tile, (player + 4 - self.curPlayer) % 4))
        self.shownTiles[tile] = 4
        self.state = 0
        self.curPlayer = player
        self.drawAboutKong = True
        self.requests = ['3 %d GANG' % player] * 4
        self.display.append(dict(action = 'GANG', player = player, tile = tile, tileCnt = self._tileCnt()))
    
    def _pung(self, player, tile, discard):
        self.hands[player].append(self.curTile)
        if self.hands[player].count(tile) < 3: raise Error(player)
        for i in range(3): self.hands[player].remove(tile)
        # offer: 0 for self, 123 for up/oppo/down
        self.packs[player].append(('PENG', tile, (player + 4 - self.curPlayer) % 4))
        self.shownTiles[tile] += 2
        if discard not in self.hands[player]: raise Error(player)
        self.hands[player].remove(discard)
        self.shownTiles[discard] += 1
        self.state = 2
        self.curPlayer = player
        self.wallLast = not self._canDrawTile((player + 1) % 4)
        self.curTile = discard
        self.requests = ['3 %d PENG %s' % (player, discard)] * 4
        self.display.append(dict(action = 'PENG', player = player, tile = discard, tileCnt = self._tileCnt()))
    
    def _chow(self, player, tile, discard):
        self.hands[player].append(self.curTile)
        self.shownTiles[self.curTile] -= 1
        color = tile[0]
        num = int(tile[1])
        for i in range(-1, 2):
            t = color + str(num + i)
            if t not in self.hands[player]: raise Error(player)
            self.hands[player].remove(t)
            self.shownTiles[t] += 1
        # offer: 123 for which tile is offered
        self.packs[player].append(('CHI', tile, int(self.curTile[1]) - num + 2))
        if discard not in self.hands[player]: raise Error(player)
        self.hands[player].remove(discard)
        self.shownTiles[discard] += 1
        self.state = 2
        self.curPlayer = player
        self.wallLast = not self._canDrawTile((player + 1) % 4)
        self.curTile = discard
        self.requests = ['3 %d CHI %s %s' % (player, tile, discard)] * 4
        self.display.append(dict(action = 'CHI', player = player, tile = discard, tileCHI = tile, tileCnt = self._tileCnt()))
    
    def _promoteKong(self, player, tile):
        self.hands[player].append(self.curTile)
        idx = -1
        for i in range(len(self.packs[player])):
            if self.packs[player][i][0] == 'PENG' and self.packs[player][i][1] == tile:
                idx = i
        if idx < 0: raise Error(player)
        self.hands[player].remove(tile)
        offer = self.packs[player][idx][2]
        self.packs[player][idx] = ('GANG', tile, offer)
        self.shownTiles[tile] = 4
        self.state = 3
        self.curPlayer = player
        self.curTile = tile
        self.drawAboutKong = True
        self.requests = ['3 %d BUGANG %s' % (player, tile)] * 4
        self.display.append(dict(action = 'BUGANG', player = player, tile = tile, tileCnt = self._tileCnt()))
    
    def _checkMahjong(self, player, isSelfDrawn = False, isAboutKong = False):
        try:
            fans = MahjongFanCalculator(
                pack = tuple(self.packs[player]),
                hand = tuple(self.hands[player]),
                winTile = self.curTile,
                flowerCount = len(self.flowers[player]),
                isSelfDrawn = isSelfDrawn,
                is4thTile = self.shownTiles[self.curTile] == 4,
                isAboutKong = isAboutKong,
                isWallLast = self.wallLast,
                seatWind = player,
                prevalentWind = self.prevalentWind,
                verbose = True
            )
            f = []
            fanCnt = 0
            for fanPoint, cnt, fanName, fanNameEn in fans:
                f.append(dict(name = fanName, cnt = cnt, value = fanPoint))
                fanCnt += fanPoint * cnt
            if fanCnt < 8: raise Error('Not Enough Fans')
            if isSelfDrawn:
                score = [-(8 + fanCnt)] * 4
                score[player] = (8 + fanCnt) * 3
                
                fan_score = [0] * 4
                fan_score[player] = fanCnt
                event = [-1, -1, -1, -1]
                event[player] = math.sqrt(score[player] / 2)

                event2 = [-1, -1, -1, -1]
                event2[player] = 3 + math.sqrt(fanCnt)
            else:
                score = [-8] * 4
                score[player] = 8 * 3 + fanCnt
                score[self.curPlayer] -= fanCnt
                
                fan_score = [0] * 4
                fan_score[player] = fanCnt
                event = [-1, -1, -1, -1]
                event[player] = math.sqrt(score[player] / 2)
                event[self.curPlayer] = -2

                event2 = [-1, -1, -1, -1]
                event2[player] = 3 + math.sqrt(fanCnt)/3
                event2[self.curPlayer] = -2

            self.display.append(dict(
                action = 'HU',
                player = player,
                fan = f,
                fanCnt = fanCnt,
                score = score
            ))
            self.round = None
            return tuple(score), tuple(fan_score), tuple(event), tuple(event2)
        except Exception as e:
            raise Error(player)
    
    def render(self, mode = 'ansi'):
        if mode == 'ansi':
            if self.viewer is None:
                self.viewer = ChineseStandardMahjongTextViewer(duplicate = self.duplicate)
                self.viewer.reset(self.initdata)
            self.viewer.render(self.display)
            self.display = []
        else:
            super(ChineseStandardMahjongEnv, self).render(mode)
    
    def close(self):
        self.closed = True