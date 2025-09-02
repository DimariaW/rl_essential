
# std lib
import os
import logging
import gc
import time
import queue
import threading
# third party lib
import numpy as np
import torch
import torch.multiprocessing as mp
import torch.distributed as torchdist
import torch.nn.parallel as torchddp
import torch.amp as torchamp
from tensorboardX import SummaryWriter
# own lib
from .. import base as rl_base
from .. import connection as rl_conn
from .. import utils as rl_utils

# init logger
debugger = logging.getLogger("debugger")


class ToDevice:
    """
    数据迁移与共享内存工具类。
    """
    def __init__(self, device, share_memory: bool = True):
        """
        初始化。
        :param device: 目标设备
        :param share_memory: 是否使用共享内存
        """
        self.device = device
        self.share_memory = share_memory
    
    @rl_utils.wrap_logging_time
    def to_device(self, index_batch):
        """
        将batch数据迁移到指定设备，并可选共享内存。
        :param index_batch: (索引, 批量数据)
        :return: (索引, 迁移后的数据)
        """
        idx, batch = index_batch
        return idx, rl_utils.to_tensor(batch, device=self.device, pin_memory=True, share_memory=self.share_memory)
    
    def __call__(self, index_batch):
        """
        使对象可直接作为函数调用，等价于to_device。
        :param index_batch: (索引, 批量数据)
        :return: (索引, 迁移后的数据)
        """
        return self.to_device(index_batch)
    

class Algorithm(rl_base.Algorithm):
    """
    分布式RL算法实现，扩展base.Algorithm，支持DDP、AMP、多进程batch接收等分布式训练功能。
    """
    def __init__(self,
                 rank: int,
                 world_size: int,
                 batch_receiver: mp.Queue,
                 model: rl_base.Model | dict, 
                 index: torch.Tensor | int,
                 device: torch.device | str,
                 logger_file_dir: str,
                 # receiver
                 num_receiver_process: int = 1, # data
                 use_receiver_thread: bool = False, # try to solve oom bugs
                 use_amp: bool = True, # forward
                 gradient_accumulation_steps: int = 1,
                 max_grad_norm: float = 32768., # backward
                 lr: float = 2.5e-4):
        """
        初始化分布式算法。
        :param rank: 当前进程rank
        :param world_size: 总进程数
        :param batch_receiver: batch接收队列
        :param model: RL模型或模型配置
        :param index: 当前模型索引
        :param device: 设备
        :param logger_file_dir: 日志目录
        :param num_receiver_process: batch接收进程数
        :param use_receiver_thread: 是否使用线程接收
        :param use_amp: 是否使用自动混合精度
        :param gradient_accumulation_steps: 梯度累积步数
        :param max_grad_norm: 最大梯度范数
        :param lr: 学习率
        """
        super().__init__()
        self.rank = rank
        self.world_size = world_size
        if self.world_size > 1:
            self.use_ddp = True
        else:
            self.use_ddp = False

        self.batch_receiver = batch_receiver 
        self.model = model
        self.index = index 
        self.device = device 
        self.logger_file_dir = logger_file_dir
         
        self.num_receiver_process = num_receiver_process
        self.use_receiver_thread = use_receiver_thread
        self.use_amp = use_amp
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_grad_norm = max_grad_norm
        self.lr = lr

    def set_weights(self, weights, index):
        """
        设置模型权重和索引。
        :param weights: 权重
        :param index: 索引
        """
        if weights is not None:
            self.model.set_weights(weights)
        if index is not None:
            self.index.data.copy_(torch.tensor(index))

    def get_weights(self):
        """
        获取模型权重和索引。
        :return: (权重, 索引)
        """
        return self.model.get_weights(), self.index.item()

    @property
    def model_id(self):
        """
        获取模型唯一标识。
        :return: (模型名, 索引)
        """
        return self.model.name, self.index.item()
    
    def forward_loss(self, batch) -> tuple[torch.Tensor, dict]:
        """
        计算loss，返回loss和info。
        :param batch: 批量数据
        :return: (loss, info)
        """
        raise NotImplementedError
    
    def update_hyperparameters(self, index: int) -> dict:
        """
        根据索引动态调整超参数。
        :param index: 当前索引
        :return: 超参数信息字典
        """
        return {}
    
    @rl_utils.wrap_logging_time()
    def backward(self, loss: torch.Tensor) -> None:
        """
        反向传播，支持AMP。
        :param loss: 损失张量
        """
        self.grad_scaler.scale(loss).backward()

    def learn(self):
        """
        算法主学习循环，包含数据接收、前向、反向、优化、日志等。
        :return: info信息字典
        """
        # zero grad
        self.optim.zero_grad()
        for i in range(self.gradient_accumulation_steps):
            # get batch
            self.receiver_idx = (self.receiver_idx + 1) % self.num_receiver_process
            #for _ in range(self.num_receiver_process):
            #    if not self.receivers[self.receiver_idx].queue_retriever.empty():
            #        break
            #    else:
            #        self.receiver_idx = (self.receiver_idx + 1) % self.num_receiver_process
            data_idx, batch = self.receivers[self.receiver_idx].recv()
            # forward
            with torchamp.autocast_mode.autocast(device_type='cuda', enabled=self.use_amp):
                loss, info = self.forward_loss(batch)
            loss = loss / self.gradient_accumulation_steps
            # backward
            self.backward(loss)
            # update
            if i == self.gradient_accumulation_steps - 1:
                with rl_utils.LoggingTimeContext(msg_prefix="optimize time consumption: "):
                    self.grad_scaler.unscale_(self.optim)
                    norm = torch.nn.utils.clip_grad_norm_(self.ddp_model.parameters(), max_norm=self.max_grad_norm)
                    self.grad_scaler.step(self.optim)
                    self.grad_scaler.update()
                self.index += 1
                # info
                info['grad_norm'] = norm.item()
                info["data_idx"] = data_idx
                info["model_idx"] = self.index.item()
                info['data_staleness'] = info["model_idx"] - info["data_idx"]
            # update model index
            del batch
        return info
    
    def receiver_thread(self, i: int):
        """
        用于多线程接收数据。
        :param i: 线程索引
        """
        while True:
            try:
                if not self.queue_main_threads[i].full():
                    data = self.receivers_threads[i].recv()
                    rl_conn.send_with_stop_flag(self.queue_main_threads[i], False, data)    
            except queue.Empty:
                rl_conn.send_with_stop_flag(self.queue_main_threads[i], True, None)
    

    @rl_utils.wrap_traceback
    def run(self):
        """
        算法主进程入口，负责初始化分布式环境、模型、优化器、接收器等，并循环执行学习。
        """
        # 1. init logger
        rl_utils.set_process_logger("debugger", file_path=os.path.join(self.logger_file_dir, f"learner_{self.rank}.txt"))
        # 2. start init ddp if use_ddp is True
        if self.use_ddp:
            debugger.debug("start to init process group...")
            os.environ['MASTER_ADDR'] = 'localhost'
            os.environ['MASTER_PORT'] = '55555'
            torchdist.init_process_group(backend='nccl', rank=self.rank, world_size=self.world_size)
            debugger.debug("successfully init process group!")
        # 3. start init model if necessary
        if isinstance(self.device, str):
            self.device = torch.device(self.device)
        if isinstance(self.model, dict):
            self.model = rl_utils.get_cls_instance(self.model)
            self.model = self.model.to(self.device)
        if  isinstance(self.index, int):
            self.index = torch.tensor(self.index)
        # 4. ddp
        if self.use_ddp:
            debugger.debug(f"start to convert model to ddp model at device: {self.device}...")
            self.ddp_model = torchddp.DistributedDataParallel(self.model, device_ids=[self.device], output_device=self.device)
            debugger.debug("successfully convert to ddp model!")
        else:
            self.ddp_model = self.model
        # 5. grad_scaler and optim
        self.grad_scaler = torchamp.GradScaler('cuda', init_scale=2, enabled=True)
        self.optim = torch.optim.AdamW(self.ddp_model.parameters(), lr=self.lr, eps=1e-8)
        # 6. create receiver
        self.to_device = ToDevice(self.device) if not self.use_receiver_thread else ToDevice(self.device, share_memory=False)
        self.receivers: list[rl_conn.MultiProcessReceiver|rl_conn.Receiver] = []
        if self.use_receiver_thread:
            # use thread receiver
            self.receivers_threads: list[rl_conn.Receiver] = []
            self.queue_main_threads: list[queue.Queue] = []
            for i in range(self.num_receiver_process):
                self.receivers_threads.append(rl_conn.Receiver(queue_receiver=self.batch_receiver, postprocess=self.to_device))
                self.queue_main_threads.append(queue.Queue(maxsize=1))
                self.receivers.append(rl_conn.Receiver(self.queue_main_threads[-1], num_sender=1))
            # thread
            self.threads = []
            for i in range(self.num_receiver_process):
                thread = threading.Thread(target=self.receiver_thread, args=(i,), name=f'receiver_thread_{i}', daemon=True)
                thread.start()
                self.threads.append(thread)
        else:
            for i in range(self.num_receiver_process):
                self.receivers.append(rl_conn.MultiProcessReceiver(queue_receiver=self.batch_receiver, postprocess=self.to_device,
                                        receive_process_logger_file_path=os.path.join(self.logger_file_dir, f"batch_receiver_{self.rank}_{i}.txt")))
        # 7. tensorboard writter
        if self.rank == 0:
            self.sw = SummaryWriter(logdir=os.path.join(self.logger_file_dir, "tensorboard"))
        
        # main loop
        self.model.train()
        self.receiver_idx, gc_idx = 0, 0
        while True:
            # learn
            learn_info = self.learn()
            # update lr
            hyperparameter_info = self.update_hyperparameters(self.index.item())
            learn_info.update(hyperparameter_info)
            # update infos
            if self.rank == 0:
                debugger.info(learn_info)
                for k, v in learn_info.items():
                    self.sw.add_scalar(f"learn_infos/{k}", scalar_value=v, global_step=learn_info['model_idx'])
            else:
                debugger.debug(learn_info)
            # free memory
            del learn_info
            gc_idx = (gc_idx+1)%100
            if gc_idx == 0:
                gc.collect()
                torch.cuda.empty_cache()
                #time.sleep(1.0)



        


