
import os
import sys
import os.path as osp
import logging
import copy
import threading
import time
import socket
import pickle
import random
import numpy as np
import ray.exceptions
import traceback
import torch
import torch.multiprocessing as mp 
import ray
import ray.actor
import queue
from tensorboardX import SummaryWriter

from .. import connection as rl_conn
from .. import base as rl_base
from .. import utils as rl_utils

from .algorithms import Algorithm
from .replay_buffers import MultiProcessReplayBufferServer, BatchReceiverServer

logger = logging.getLogger("debugger")


class LearnerServer:
    """
    分布式学习器服务端，负责模型权重同步、学习进程和回放缓冲区的管理。
    """
    def __init__(self, 
                 logger_file_dir: str,
                 # model
                 model_cfg: dict,
                 model_weights_path: str | None,
                 cache_intervals: int,
                 save_intervals: int,
                 put_weights_to_ray: bool,
                 # learner
                 num_learners: int,
                 learner_cfg: dict,
                 # replay buffer
                 num_replay_buffer_servers: int,
                 replay_buffer_server_cfg: dict,
                 remote_replay_buffer_server: bool = False,
                 num_cpus_remote_replay_buffer_server: int | str = 'auto',
                 batch_receiver_num: int | str = 'auto',
                 batch_receiver_num_batch_maker: int | str = 'auto',
                 ):
        """
        初始化分布式学习器服务端。
        :param logger_file_dir: 日志目录
        :param model_cfg: 模型配置
        :param model_weights_path: 权重文件路径
        :param cache_intervals: 缓存间隔
        :param save_intervals: 保存间隔
        :param put_weights_to_ray: 是否同步权重到ray
        :param num_learners: 学习器数量
        :param learner_cfg: 学习器配置
        :param num_replay_buffer_servers: 回放缓冲区服务数量
        :param replay_buffer_server_cfg: 回放缓冲区配置
        :param remote_replay_buffer_server: 是否远程回放
        :param num_cpus_remote_replay_buffer_server: 远程回放CPU数
        :param batch_receiver_num: batch接收器数量
        :param batch_receiver_num_batch_maker: batch打包器数量
        """
        mp.set_start_method("spawn")
        # system parameters
        self.logger_file_dir = logger_file_dir
        # model parameters
        self.model_cfg = model_cfg
        self.model_weights_path = model_weights_path
        self.cache_intervals = cache_intervals
        self.save_intervals = save_intervals
        self.put_weights_to_ray = put_weights_to_ray
        # learner parameters
        self.num_learners = num_learners
        self.learner_cfg = learner_cfg
        # replay_buffer parameters
        self.num_replay_buffer_servers = num_replay_buffer_servers
        self.replay_buffer_server_cfg = replay_buffer_server_cfg
        # remote replay buffer server parameters
        self.remote_replay_buffer_server = remote_replay_buffer_server
        self.num_cpus_remote_replay_buffer_server = replay_buffer_server_cfg.get('num_batch_maker', 0) + 4 \
            if num_cpus_remote_replay_buffer_server == 'auto' else num_cpus_remote_replay_buffer_server
        self.batch_receiver_num = num_learners if batch_receiver_num == 'auto' else batch_receiver_num
        self.batch_receiver_num_batch_maker = num_replay_buffer_servers * replay_buffer_server_cfg.get('num_batch_maker', 1) // self.batch_receiver_num \
            if batch_receiver_num_batch_maker == 'auto' else batch_receiver_num_batch_maker
        # replay_buffer的个数必须大于等于learner的个数，replay_buffer的个数必须是learner的倍数
        assert self.num_replay_buffer_servers >= self.num_learners
        assert self.num_replay_buffer_servers % self.num_learners == 0
        assert self.batch_receiver_num >= self.num_learners
        assert self.batch_receiver_num % self.num_learners == 0
        assert self.num_replay_buffer_servers % self.batch_receiver_num == 0
        """
        1. set logger
        """
        rl_utils.set_process_logger("debugger", file_path=osp.join(logger_file_dir, "learner_server.txt"))
        """
        2. create model and index, then turn them to share memory
        """
        # devices
        self.devices = [torch.device(f"cuda:{i}") for i in range(self.num_learners)]
        self.main_device = self.devices[0]
        # model index
        self.model: rl_base.Model = rl_utils.get_cls_instance(model_cfg).to(self.main_device)
        self.index = torch.tensor(0)
        if model_weights_path is not None:
            self.model.set_weights(pickle.load(open(model_weights_path, "rb")))
        # share memory
        self.model = self.model.share_memory()
        self.index.share_memory_()
        # info
        logger.info("successfully cache model weights to ray and create model share memory!")
        """
        3. start learner process
        """
        self.batch_receivers: list[mp.Queue] = []
        self.learners: list[Algorithm] = []
        learner_cls = rl_utils.load_pyobject(learner_cfg['cls_name'])
        learner_params = {k: v for k, v in learner_cfg.items()} 
        learner_params.pop("cls_name")
        for i in range(self.num_learners):
            self.batch_receivers.append(mp.Queue(maxsize=2))
            self.learners.append(learner_cls(
                                            i,
                                            self.num_learners, 
                                            self.batch_receivers[i], 
                                            self.model if i==0 else model_cfg, 
                                            self.index if i==0 else self.index.item(), 
                                            self.devices[i], 
                                            logger_file_dir,
                                            **learner_params
                                            ))
            self.learners[i].start()
        logger.info(f"successfully start {self.num_learners} learner process!")
        """
        4. start multiple replay buffers
        """
        ip = socket.gethostbyname(socket.gethostname())
        if self.remote_replay_buffer_server:
            self.remote_replay_buffer_servers = []
            self.replay_buffer_addresses = []

            self.batch_receiver_servers: list[BatchReceiverServer] = []
            for i in range(self.batch_receiver_num):
                self.batch_receiver_servers.append(BatchReceiverServer(
                                                                    4444+2*i,
                                                                    self.batch_receivers[int(i/self.batch_receiver_num*self.num_learners)],
                                                                    osp.join(logger_file_dir, f"batch_receiver_{i}"),
                                                                    self.batch_receiver_num_batch_maker
                                                                    ))
                self.batch_receiver_servers[i].start()
                logger.info(f"successfully start batch receiver {i} at port {4444+2*i}, connecting to learner {int(i/self.batch_receiver_num*self.num_learners)}")
            # remote replay buffer server
            time.sleep(3)
            for i in range(self.num_replay_buffer_servers):    
                self.remote_replay_buffer_servers.append(
                    ray.remote(num_cpus=self.num_cpus_remote_replay_buffer_server, num_gpus=0, scheduling_strategy='SPREAD')(ReplayBufferServer).remote(
                        i,
                        (ip, 4444+2*int(i/self.num_replay_buffer_servers*self.batch_receiver_num)),
                        osp.join(logger_file_dir, f"remote_replay_buffer_{i}"),
                        replay_buffer_server_cfg
                    )
                )
                ray.get(self.remote_replay_buffer_servers[i].run.remote())
                self.replay_buffer_addresses.append(ray.get(self.remote_replay_buffer_servers[i].sync_address.remote()))
                logger.info(f"successfully start remote replay buffer {i} at {self.replay_buffer_addresses[-1][0]}:{self.replay_buffer_addresses[-1][1]}, \
                              connecting to batch_receiver {ip}: {4444+2*int(i/self.num_replay_buffer_servers*self.batch_receiver_num)}!")
        else:
            self.replay_buffer_servers: list[MultiProcessReplayBufferServer] = []
            self.replay_buffer_addresses = []
            replay_buffer_server_cls = rl_utils.load_pyobject(replay_buffer_server_cfg['cls_name'])
            replay_buffer_server_params = {k: v for k, v in replay_buffer_server_cfg.items()} 
            replay_buffer_server_params.pop("cls_name")
            for i in range(self.num_replay_buffer_servers):
                self.replay_buffer_servers.append(replay_buffer_server_cls(
                                                                        4444+2*i,
                                                                        self.batch_receivers[int(i/self.num_replay_buffer_servers*self.num_learners)],
                                                                        osp.join(logger_file_dir, f"replay_buffer_{i}"),
                                                                        **replay_buffer_server_params
                                                                        ))
                self.replay_buffer_servers[i].start()
                self.replay_buffer_addresses.append((ip, 4444+2*i))
                logger.info(f"successfully start replay buffer {i} at port {4444+2*i}, connecting to learner {int(i/self.num_replay_buffer_servers*self.num_learners)}")
        """
        5. start weight update thread
        """
        if self.put_weights_to_ray:
            threading.Thread(target=self.update_weights_ref_thread, daemon=True).start()
        else:
            threading.Thread(target=self.update_weights, daemon=True).start()
    
    def update_weights(self):
        """
        定期更新和保存模型权重。
        """
        self.cached_model_id, self.cached_model_weights = (self.model.name, self.index.item()), self.model.get_weights()
        saved_model_id = self.cached_model_id
        while True:
            if self.index.item() - self.cached_model_id[1] >= self.cache_intervals:
                weights = self.model.get_weights()
                self.cached_model_id, self.cached_model_weights = (self.model.name, self.index.item()), weights
                if self.cached_model_id[1] - saved_model_id[1] >= self.save_intervals:
                    saved_model_id = self.cached_model_id
                    save_dir = osp.join(self.logger_file_dir, "model")
                    os.makedirs(save_dir, exist_ok=True)
                    pickle.dump(weights, file=open(os.path.join(save_dir, f"{saved_model_id[0]}_{saved_model_id[1]}.pickle"), "wb"))

    def update_weights_ref_thread(self):
        """
        定期将模型权重同步到ray对象引用。
        """
        self.cached_model_id, self.cached_model_weights_ref = (self.model.name, self.index.item()), ray.put(self.model.get_weights())
        saved_model_id = self.cached_model_id
        while True:
            if self.index.item() - self.cached_model_id[1] >= self.cache_intervals:
                weights = self.model.get_weights()
                self.cached_model_id, self.cached_model_weights_ref = (self.model.name, self.index.item()), ray.put(weights)
                if self.cached_model_id[1] - saved_model_id[1] >= self.save_intervals:
                    saved_model_id = self.cached_model_id
                    save_dir = osp.join(self.logger_file_dir, "model")
                    os.makedirs(save_dir, exist_ok=True)
                    pickle.dump(weights, file=open(os.path.join(save_dir, f"{saved_model_id[0]}_{saved_model_id[1]}.pickle"), "wb"))
    
    def sync_weights_ref(self) -> tuple[tuple[str, int], ray.ObjectRef]:
        """
        获取当前缓存的模型权重引用。
        :return: (模型名, 索引), 权重ref
        """
        while not hasattr(self, "cached_model_id"):
            pass
        return self.cached_model_id, self.cached_model_weights_ref
    
    def sync_addresses(self) -> list[tuple[str, int]]:
        """
        获取回放缓冲区服务的地址列表。
        :return: 地址列表
        """
        return self.replay_buffer_addresses
    
    def sync_name(self) -> str:
        """
        获取模型名称。
        :return: 模型名
        """
        return self.model.name
    
    def stop(self):
        """
        停止所有学习器和回放缓冲区服务。
        """
        if hasattr(self, "learners"):
            for learner in self.learners:
                learner.stop()
        if hasattr(self, "replay_buffer_servers"):
            for replay_buffer_server in self.replay_buffer_servers:
                replay_buffer_server.stop()
        if hasattr(self, "batch_receiver_servers"):
            for batch_receiver_server in self.batch_receiver_servers:
                batch_receiver_server.stop()
        logger.info(f"successfully stop all learners and replay buffer servers!")
    
    def __del__(self):
        """
        析构函数，自动停止所有服务。
        """
        self.stop()


class ReplayBufferServer:
    """
    分布式回放缓冲区服务端，负责与batch接收器通信并管理回放缓冲区。
    """
    def __init__(self, 
                 i: int,
                 batch_receiver_addr: tuple[str, int],
                 logger_file_dir: str,
                 replay_buffer_server_cfg: dict):
        """
        初始化回放缓冲区服务端。
        :param i: 服务编号
        :param batch_receiver_addr: batch接收器地址
        :param logger_file_dir: 日志目录
        :param replay_buffer_server_cfg: 回放缓冲区配置
        """
        mp.set_start_method("spawn")
        self.i = i
        self.batch_receiver_addr = batch_receiver_addr
        self.logger_file_dir = logger_file_dir
        self.replay_buffer_server_cfg = replay_buffer_server_cfg
        """
        1. set logger
        """
        rl_utils.set_process_logger("debugger", file_path=osp.join(logger_file_dir, f"replay_buffer_server_{i}.txt"))
        """
        2. start replay buffers
        """
        replay_buffer_server_cls = rl_utils.load_pyobject(replay_buffer_server_cfg['cls_name'])
        replay_buffer_server_params = {k: v for k, v in replay_buffer_server_cfg.items()} 
        replay_buffer_server_params.pop("cls_name")
        
        self.batch_receiver = mp.Queue(maxsize=2)
        self.replay_buffer_server = replay_buffer_server_cls(7777+2*i, 
                                                             self.batch_receiver,
                                                             osp.join(logger_file_dir, f"replay_buffer_{i}"),
                                                            **replay_buffer_server_params
                                                            )
        self.replay_buffer_server.start()
        logger.info(f"successfully start replay buffer {i} at port {7777+2*i}")
        """
        3. start connecting to batch receiver
        """
        self.conn = rl_conn.connect_socket_connection(self.batch_receiver_addr[0], self.batch_receiver_addr[1])
        logger.info(f"successfully connect to batch receiver {self.batch_receiver_addr[0]}:{self.batch_receiver_addr[1]}!")
    
    def _send_thread(self):
        """
        后台线程：不断从batch接收器接收数据并发送。
        """
        logging_freq = 300
        receiver = rl_conn.Receiver(self.batch_receiver, num_sender=-1, logging_freq=logging_freq)
        while True:
            data = receiver.recv()
            self.conn.send(data)
    
    def run(self):
        """
        启动发送线程。
        """
        # 1. start send thread
        threading.Thread(target=self._send_thread, daemon=True).start()
    
    def sync_address(self) -> tuple[str, int]:
        """
        获取本服务的地址。
        :return: (ip, 端口)
        """
        ip = socket.gethostbyname(socket.gethostname())
        return (ip, 7777+2*self.i)


class InfoWriter:
    """
    采样信息写入器，将采样信息写入tensorboard。
    """
    def __init__(self, 
                 i: int, 
                 logger_file_dir: str, 
                 queue_receiver: mp.Queue):
        """
        初始化采样信息写入器。
        :param i: 编号
        :param logger_file_dir: 日志目录
        :param queue_receiver: 信息接收队列
        """
        self.i = i
        self.logger_file_dir = logger_file_dir
        self.queue_receiver = queue_receiver
    
    @rl_utils.wrap_traceback
    def run(self):
        """
        主循环：不断从队列接收采样信息并写入tensorboard。
        """
        rl_utils.set_process_logger("debugger", file_path=osp.join(self.logger_file_dir, f"info_writer_{self.i}.txt"))
        sw = SummaryWriter(logdir=osp.join(self.logger_file_dir, f"tensorboard_{self.i}"))
        logging_freq = 300
        receiver = rl_conn.Receiver(self.queue_receiver, num_sender=-1, logging_freq=logging_freq)
        global_step = 0
        while True:
            infos: list[dict[str, float]] = receiver.recv()
            for info in infos:
                global_step += 1
                for k, v in info.items():
                    sw.add_scalar(f"sample_infos/{k}", v, global_step)
                if global_step % logging_freq == 0:
                    logger.debug(f"steps: {global_step}, infos: {info}")
    
    def start(self, daemon=True):
        """
        启动写入进程。
        :param daemon: 是否守护进程
        """
        self.process = mp.Process(target=self.run, daemon=daemon)
        self.process.start()
    
    def stop(self):
        """
        停止写入进程。
        """
        if hasattr(self, "process"):
            self.process.terminate()
            self.process.join()


class ModelDispatcher:
    """
    模型权重分发与采样任务调度器，负责权重同步和采样任务分发。
    """
    def __init__(self, 
                 i: int,
                 learner_servers_list: list[LearnerServer],
                 logger_file_dir: str, 
                 # sync_time_intervals
                 sync_weights_ref_time_intervals: int,
                 # actor
                 num_actors: int, 
                 num_threads: int,
                 actor_cfg: dict,
                 num_cpus_per_actor: int = 1,
                 restart_actor_when_actor_died_error: bool = False):
        """
        初始化模型分发器。
        :param i: 编号
        :param learner_servers_list: 学习器服务列表
        :param logger_file_dir: 日志目录
        :param sync_weights_ref_time_intervals: 权重同步间隔
        :param num_actors: 采样器数量
        :param num_threads: 线程数
        :param actor_cfg: 采样器配置
        :param num_cpus_per_actor: 每个采样器CPU数
        :param restart_actor_when_actor_died_error: 采样器异常时是否重启
        """
        """ 
        learner_server为ray的remote object

        1. 从learner_server中每sync_weights_ref_time_intervals秒同步一次权重索引
        2. 创建num_threads线程用来同步权重到actor
        """
        """
        1. start logging
        """
        mp.set_start_method("spawn")
        rl_utils.set_process_logger("debugger", file_path=osp.join(logger_file_dir, f"model_dispatcher_{i}.txt"))
        # server
        self.learner_servers: dict[str, LearnerServer] = {ray.get(learner_server.sync_name.remote()): learner_server for learner_server in learner_servers_list}
        self.replay_buffer_addresses: dict[str, list[tuple[str, int]]] = {name: ray.get(learner_server.sync_addresses.remote()) for name, learner_server in self.learner_servers.items()}
        # sync weights from learner_servers
        self.sync_weights_ref_time_intervals = sync_weights_ref_time_intervals
        # cached models for each learner_servers
        self.cached_model_ids: dict[str, tuple[str, int]] = {}
        self.cached_model_weights_refs: dict[str, ray.ObjectRef] = {}

        # actor cfg
        self.num_actors = num_actors
        self.num_threads = num_threads
        self.actor_cfg = actor_cfg
        self.num_cpus_per_actor = num_cpus_per_actor
        self.restart_actor_when_actor_died_error = restart_actor_when_actor_died_error
        
        # start info_writer
        self.info_sender = mp.Queue(maxsize=10)
        self.info_writer = InfoWriter(i, logger_file_dir, self.info_sender)
        self.info_writer.start()
        logger.info(f"successfully start info_writer_{i}!")

        # logging
        logger.info(f"successfully start model_dispatcher_{i}!")
    
    def stop(self):
        """
        停止信息写入器。
        """
        if hasattr(self, "info_writer"):
            self.info_writer.stop()
        logger.info(f"successfully stopped!")
    
    def __del__(self):
        """
        析构函数，自动停止信息写入器。
        """
        self.stop()

    @rl_utils.wrap_traceback
    def sync_weights_ref_thread(self, learner_server_name: str):
        """
        后台线程：定期同步指定学习器的权重引用。
        :param learner_server_name: 学习器名称
        """
        while True:
            self.cached_model_ids[learner_server_name], self.cached_model_weights_refs[learner_server_name] = \
                ray.get(self.learner_servers[learner_server_name].sync_weights_ref.remote())
            time.sleep(self.sync_weights_ref_time_intervals)

    @rl_utils.wrap_traceback
    def sample_thread(self):
        """
        后台线程：循环分发采样任务并收集采样信息。
        """
        # 创建actor_cls, actor_params
        actor_cls = rl_utils.load_pyobject(self.actor_cfg['cls_name'])
        actor_params = {k: v for k, v in self.actor_cfg.items()} 
        actor_params.pop("cls_name")
   
        # 创建sample task
        task_to_actors = {}

        ## create actors
        start_idx = random.randint(0, 100)
        for curr_actor_idx in range(self.num_actors//self.num_threads):
            actor = ray.remote(num_cpus=self.num_cpus_per_actor, num_gpus=0, scheduling_strategy='SPREAD')(actor_cls).remote(
                                                                        {name: addrs[(start_idx+curr_actor_idx)%len(addrs)] \
                                                                         for name, addrs in self.replay_buffer_addresses.items()},
                                                                        **actor_params
                                                                        )
            
            future = actor.act.remote({name: (self.cached_model_ids[name], self.cached_model_weights_refs[name]) \
                                         for name in self.learner_servers.keys()})
            task_to_actors[future] = actor
        
        # main loop
        logging_idx, logging_freq = 0, 300
        while True:
            readys, others = ray.wait(list(task_to_actors.keys()), num_returns=len(task_to_actors), timeout=0.03, fetch_local=True)
            new_task_to_actors = {other: task_to_actors[other] for other in others}
            if len(readys) == 0:
                task_to_actors = new_task_to_actors
                continue
            # update logging idx
            logging_idx = (logging_idx + 1) % logging_freq
            with rl_utils.LoggingTimeContext(msg_prefix=f"time for ray.get {len(readys)} futures: ", enabled = logging_idx == 0):
                infos = []
                for future in readys:
                    try:
                        info = ray.get(future)
                    except ray.exceptions.ActorDiedError:
                        # actor died, release it's resources
                        logger.error(traceback.format_exc())
                        ray.kill(task_to_actors[future])
                        # restart
                        if self.restart_actor_when_actor_died_error:
                            curr_actor_idx += 1
                            actor = ray.remote(num_cpus=self.num_cpus_per_actor, num_gpus=0, scheduling_strategy='SPREAD')(actor_cls).remote(
                                                                        {name: addrs[(start_idx+curr_actor_idx)%len(addrs)] \
                                                                         for name, addrs in self.replay_buffer_addresses.items()},
                                                                        **actor_params
                                                                        )
            
                            future = actor.act.remote({name: (self.cached_model_ids[name], self.cached_model_weights_refs[name]) \
                                                         for name in self.learner_servers.keys()})
                            new_task_to_actors[future] = actor
                        else:
                            raise
                    else:
                        if info is not None:
                            infos.append(info)
                        # create new remote sample task
                        actor = task_to_actors[future]
                        new_future = actor.act.remote({name: (self.cached_model_ids[name], self.cached_model_weights_refs[name]) \
                                                       for name in self.learner_servers.keys()})
                        new_task_to_actors[new_future] = actor
                if len(infos) > 0:
                    try:
                        rl_conn.send_with_stop_flag(self.info_sender, False, infos, block=False)
                    except queue.Full:
                        logger.debug(f"info_sender is full, drop infos!")
            task_to_actors = new_task_to_actors

    def run(self) -> None:
        """
        启动所有权重同步和采样线程。
        """
        # 1. start sync_cached_weights_ref_thread
        for name in self.learner_servers.keys():
            threading.Thread(target=self.sync_weights_ref_thread, args=(name,), daemon=True).start()
            time.sleep(1)
        while not len(self.cached_model_ids) == len(self.learner_servers):
            time.sleep(1)
        # 2. start sample_thread
        for _ in range(self.num_threads):
            threading.Thread(target=self.sample_thread, daemon=True).start()
            time.sleep(1)
        

class LocalLauncher:
    """
    本地多进程/多节点启动器，负责创建学习器服务和模型分发器。
    """
    def __init__(self, 
                 logger_file_dir: str):
        """
        初始化本地启动器。
        :param logger_file_dir: 日志目录
        """
        self.logger_file_dir = logger_file_dir
        rl_utils.set_process_logger("debugger")
        
        self.learner_servers: list[ray.actor.ActorClass] = []
        self.model_dispatchers: list[ray.actor.ActorClass] = []

    def create_learner_server(self, 
                              num_cpus: int,
                              num_gpus: int,
                              # model
                              model_cfg: dict,
                              model_weights_path: str | None,
                              cache_intervals: int,
                              save_intervals: int,
                              put_weights_to_ray: bool,
                              # learner
                              num_learners: int,
                              learner_cfg: dict,
                              # replay buffer
                              num_replay_buffer_servers: int,
                              replay_buffer_server_cfg: dict,
                              remote_replay_buffer_server: bool = False,
                              num_cpus_remote_replay_buffer_server: int | str = 'auto',
                              batch_receiver_num: int | str = 'auto',
                              batch_receiver_num_batch_maker: int | str = 'auto') -> ray.actor.ActorClass:
        """
        创建分布式学习器服务端。
        :return: ray actor对象
        """
        learner_server = ray.remote(num_cpus=num_cpus, num_gpus=num_gpus)(LearnerServer).remote(
            osp.join(self.logger_file_dir, f"learner_server_{len(self.learner_servers)}"),
             # model
            model_cfg = model_cfg,
            model_weights_path = model_weights_path,
            cache_intervals = cache_intervals,
            save_intervals = save_intervals,
            put_weights_to_ray = put_weights_to_ray,
            # learner
            num_learners = num_learners,
            learner_cfg = learner_cfg,
            # replay buffer
            num_replay_buffer_servers = num_replay_buffer_servers,
            replay_buffer_server_cfg = replay_buffer_server_cfg,
            remote_replay_buffer_server = remote_replay_buffer_server,
            num_cpus_remote_replay_buffer_server = num_cpus_remote_replay_buffer_server,
            batch_receiver_num = batch_receiver_num,
            batch_receiver_num_batch_maker = batch_receiver_num_batch_maker
            )
        name = ray.get(learner_server.sync_name.remote())
        logger.info(f"successfully launch learner server {name}!")
        for i, (ip, port) in enumerate(ray.get(learner_server.sync_addresses.remote())):
            logger.info(f"replay buffer {name}:{i} starts to listen {ip}:{port}... ")
        
        self.learner_servers.append(learner_server)
        return learner_server
    
    def create_model_dispatcher(self,
                                 num_cpus: int,
                                 num_gpus: int,
                                 # sync_time_intervals
                                 sync_weights_ref_time_intervals: int,
                                 # actor
                                 num_actors: int, 
                                 num_threads: int,
                                 actor_cfg: dict,
                                 num_cpus_per_actor: int = 1,
                                 restart_actor_when_actor_died_error: bool = False) -> ray.actor.ActorClass:
        """
        创建模型分发器。
        :return: ray actor对象
        """
        model_dispatcher = ray.remote(num_cpus=num_cpus, num_gpus=num_gpus)(ModelDispatcher).remote(
            len(self.model_dispatchers),
            self.learner_servers,
            osp.join(self.logger_file_dir, f"model_dispatcher"),
            # sync_time_intervals
            sync_weights_ref_time_intervals = sync_weights_ref_time_intervals,
            # actor
            num_actors = num_actors,
            num_threads = num_threads,
            actor_cfg = actor_cfg,
            num_cpus_per_actor = num_cpus_per_actor,
            restart_actor_when_actor_died_error = restart_actor_when_actor_died_error
        )
        ray.get(model_dispatcher.run.remote())
        logger.info(f"successfully start model_dispatcher {len(self.model_dispatchers)}!")
        
        self.model_dispatchers.append(model_dispatcher)
        return model_dispatcher
    
            
        