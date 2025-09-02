
import os
import logging
import pickle
import zlib

import numpy as np
import torch
import torch.multiprocessing as mp
from collections import deque

from ..base import ReplayBuffer
from ..connection import Receiver, MultiProcessJobExecutors, QueueCommunicator, send_with_stop_flag
from .. import utils as rl_utils


debugger = logging.getLogger("debugger")


class BatchMaker:
    def __init__(self, 
                 device: str = "cpu"):
        self.device = torch.device(device)

    def __call__(self, index_moms: tuple[int, list]):
        return self.make_batch(index_moms)

    @rl_utils.wrap_logging_time
    def make_batch(self, index_moms: tuple[int, list]):
        index, moms = index_moms
        moms = [pickle.loads(zlib.decompress(mom)) for mom in moms]
        batch = rl_utils.batchify(moms)
        batch = rl_utils.to_tensor(batch, device=self.device, share_memory=True)
        return index, batch


class BatchMaker4PackedMoments:
    def __init__(self, device: str = 'cpu'):
        self.device = torch.device(device)
    
    def __call__(self, index_moms: tuple[int, list]):
        return self.make_batch(index_moms)

    @rl_utils.wrap_logging_time
    def make_batch(self, index_moms: tuple[int, list]):
        index, packed_moms = index_moms
        moms = []
        for packed_mom in packed_moms:
            moms.extend(pickle.loads(zlib.decompress(packed_mom)))
        batch = rl_utils.batchify(moms)
        batch = rl_utils.to_tensor(batch, device=self.device, share_memory=True)
        return index, batch


class BatchMakerPostCompress:
    def __call__(self, index_moms: tuple[int, list]):
        return self.make_batch(index_moms)

    @rl_utils.wrap_logging_time
    def make_batch(self, index_moms: tuple[int, list]) -> tuple[int, bytes]:
        index, moms = index_moms
        moms = [pickle.loads(zlib.decompress(mom)) for mom in moms]
        batch = rl_utils.batchify(moms)
        batch = zlib.compress(pickle.dumps(batch))
        return index, batch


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
        batch = zlib.compress(pickle.dumps(batch))
        return index, batch


class BatchMakerDeCompress:
    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)

    def __call__(self, index_batch: tuple[int, bytes]):
        return self.make_batch(index_batch)

    @rl_utils.wrap_logging_time
    def make_batch(self, index_batch: tuple[int, bytes]):
        index, batch = index_batch
        batch = pickle.loads(zlib.decompress(batch))
        batch = rl_utils.to_tensor(batch, device=self.device, share_memory=True)
        return index, batch


class MultiProcessReplayBuffer(ReplayBuffer):
    def __init__(self, 
                 # receive moments
                 mom_receiver: mp.Queue,
                 # send batch
                 batch_sender: mp.Queue, 
                 # logger file dir
                 logger_file_dir: str | None,
                 # cache params
                 maxlen: int, 
                 # sample params
                 start_sample_size: int,
                 data_reuse: int,
                 priority_replay: bool, 
                 batch_size: int,
                 # batch maker
                 num_batch_maker: int,
                 batch_maker_cfg: dict
                 ):
        """multiporcess replaybuffer需要在新的进程中运行，因此在原进程中，仅仅保存一些基本的参数，初始化工作需要在run函数中实现
        """
        super().__init__()
        self.mom_receiver = mom_receiver
        self.batch_sender = batch_sender

        self.maxlen = maxlen
        
        self.start_sample_size = start_sample_size
        self.data_reuse = data_reuse
        self.priority_replay = priority_replay
        self.batch_size = batch_size
        
        self.num_batch_maker = num_batch_maker
        self.batch_maker_cfg = batch_maker_cfg
        self.logger_file_dir = logger_file_dir


    def cache(self, moments):
        self.memory.extend(moments)
        self.received += len(moments)
    
    @rl_utils.wrap_logging_time
    def sample_batch_size(self):
        gumbel = np.log(np.random.exponential(scale=1, size=self.maxlen))
        offset = self.maxlen - len(self.memory)
        neg_logprob_minus_gumbel = (gumbel - self.priority)[offset:]
        partial_ordered_indexes = np.argpartition(neg_logprob_minus_gumbel, self.batch_size)
        data = [self.memory[idx] for idx in partial_ordered_indexes[:self.batch_size]]
        indexes, moms = list(zip(*data))
        return int(np.mean(indexes)), moms

    def sample(self):
        num_received = self.start_sample_size
        while True:
            current_received = self.received
            if current_received >= self.start_sample_size and \
                (current_received - num_received) * self.data_reuse >= self.batch_size:
                num_received += (self.batch_size // self.data_reuse + 1)
                yield self.sample_batch_size()
    
    @rl_utils.wrap_traceback
    def run(self):
        # 1. set logger, 默认都是用debugger为名字的logger
        rl_utils.set_process_logger("debugger", file_path=os.path.join(self.logger_file_dir, "replay_buffer.txt") if self.logger_file_dir is not None else None)
        # cache
        self.memory: deque = deque(maxlen=self.maxlen)
        self.received = 0
        # sample
        self.priority = np.log(np.arange(self.maxlen) + 1) if self.priority_replay else np.log(np.ones(self.maxlen))
        # batch maker
        mp_batch_makers = MultiProcessJobExecutors(rl_utils.get_cls_instance(self.batch_maker_cfg), 
                                                   self.sample(), 
                                                   self.num_batch_maker, 
                                                   self.batch_sender,
                                                   name_prefix="batch_maker", 
                                                   logger_file_dir=os.path.join(self.logger_file_dir, "batch_maker")\
                                                    if self.logger_file_dir is not None else None)
        
        receiver = Receiver(self.mom_receiver, num_sender=-1, logging_freq=300)
        mp_batch_makers.start()
        
        logging_idx, logging_freq = 0, 300
        while True:
            logging_idx = (logging_idx + 1) % logging_freq

            datas = receiver.recv()
            with rl_utils.LoggingTimeContext(msg_prefix='foreach cache', enabled= logging_idx == 0):
                self.cache(datas)
                if logging_idx == 0:
                    debugger.debug(f"currently receive {self.received} data!")


class MultiProcessReplayBufferServer:
    def __init__(self,
                 # 接收数据的端口好
                 port: int,
                 # send batch
                 batch_sender: mp.Queue, 
                 # logger file dir
                 logger_file_dir: str | None,
                 # 接收数据的进程数 
                 num_conns_group: int, 
                 # cache params
                 maxlen: int, 
                 # sample params
                 start_sample_size: int,
                 data_reuse: int,
                 priority_replay: bool, 
                 batch_size: int,
                 # batch maker
                 num_batch_maker: int,
                 batch_maker_cfg: dict):
        
        self.port = port
        self.batch_sender = batch_sender
        self.logger_file_dir = logger_file_dir
        
        self.num_conns_group = num_conns_group

        self.maxlen = maxlen
        self.start_sample_size = start_sample_size
        self.data_reuse = data_reuse
        self.priority_replay = priority_replay
        self.batch_size = batch_size
        
        self.num_batch_maker = num_batch_maker
        self.batch_maker_cfg = batch_maker_cfg
       
    @rl_utils.wrap_traceback
    def run(self):
        # 1. set logger, 默认都是用debugger为名字的logger
        rl_utils.set_process_logger("debugger", file_path=os.path.join(self.logger_file_dir, "replay_buffer_server.txt") if self.logger_file_dir is not None else None)
        # 2. create replay buffer
        self.mom_sender = mp.Queue(maxsize=4)
        self.replay_buffer_proc = MultiProcessReplayBuffer(self.mom_sender, self.batch_sender, self.logger_file_dir, 
                                                           self.maxlen, self.start_sample_size, self.data_reuse, self.priority_replay, self.batch_size,
                                                           self.num_batch_maker, self.batch_maker_cfg)
        self.replay_buffer_proc.start()
        # 3. create data server
        self.server = QueueCommunicator(self.port, self.num_conns_group)
        self.server.run()
        while True:
            _, _, data = self.server.recv()
            send_with_stop_flag(self.mom_sender, False, data)
    
    def start(self, daemon: bool = False):
        self.proc = mp.Process(target=self.run, name='ReplayBufferServer', daemon=daemon)
        self.proc.start()

    def stop(self) -> None:
        if hasattr(self, "replay_buffer_proc"):
            self.replay_buffer_proc.stop()
        if hasattr(self, 'proc') and self.proc.is_alive():
            self.proc.terminate()
            self.proc.join()


def batch_generator(batch_receiver: mp.Queue):
    receiver = Receiver(batch_receiver, num_sender=1, logging_freq=300)
    while True:
        yield receiver.recv()


class BatchReceiverServer:
    def __init__(self,
                 # 接收数据的端口好
                 port: int,
                 # send batch
                 batch_sender: mp.Queue, 
                 # logger file dir
                 logger_file_dir: str | None,
                 num_batch_maker: int,
                 ):
        
        self.port = port
        self.batch_sender = batch_sender
        self.logger_file_dir = logger_file_dir
        
        self.num_batch_maker = num_batch_maker
    
    @rl_utils.wrap_traceback
    def run(self):
        # 1. set logger, 默认都是用debugger为名字的logger
        rl_utils.set_process_logger("debugger", file_path=os.path.join(self.logger_file_dir, "batch_receiver_server.txt") 
                                    if self.logger_file_dir is not None else None)
        # 2. create replay buffer
        self.batch_receiver = mp.Queue(maxsize=2)
        mp_batch_makers = MultiProcessJobExecutors(BatchMakerDeCompress(), 
                                                   batch_generator(self.batch_receiver), 
                                                   self.num_batch_maker, 
                                                   self.batch_sender,
                                                   name_prefix="batch_maker", 
                                                   logger_file_dir=os.path.join(self.logger_file_dir, "batch_maker")\
                                                    if self.logger_file_dir is not None else None)
        mp_batch_makers.start()
        # 3. create data server
        self.server = QueueCommunicator(self.port)
        self.server.run()
        logging_idx, logging_freq = 0, 300
        while True:
            _, _, data = self.server.recv()
            logging_idx = (logging_idx + 1) % logging_freq
            if not self.batch_receiver.full():
                send_with_stop_flag(self.batch_receiver, False, data)
            else:
                if logging_idx == 0:
                    debugger.debug("batch receiver is full, drop the data!")
    
    def start(self, daemon: bool = False):
        self.proc = mp.Process(target=self.run, name='BatchReceiverServer', daemon=daemon)
        self.proc.start()

    def stop(self) -> None:
        if hasattr(self, 'proc') and self.proc.is_alive():
            self.proc.terminate()
            self.proc.join()