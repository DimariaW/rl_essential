"""
多进程队列通信协议封装，支持带停止标志的安全数据传输。
提供Receiver、MultiProcessReceiver、MultiProcessJobExecutors等并发任务执行与结果收集工具。
"""
from __future__ import annotations

import numpy as np
import torch.multiprocessing as mp
import logging
import queue
import os
import threading
import time

from .. import utils
from typing import Any, Callable, Iterator, Optional

"""
queue send receive protocal

when end sending, send a is_stop flag.
when receive all data, throw a queue.Empty error.
"""
debugger = logging.getLogger("debugger")


def send_with_stop_flag(queue_sender: mp.Queue, is_stop: bool, data: Any,
                        block: bool = True, timeout: Optional[float] = None) -> None:
    """
    封装queue.put，支持带停止标志的数据发送。
    若队列满则阻塞并输出debug日志。
    :param queue_sender: 目标队列
    :param is_stop: 是否为停止标志
    :param data: 发送的数据
    :param block: 是否阻塞
    :param timeout: 超时时间
    """
    if block is True and timeout is None:
        while True:
            try:
                queue_sender.put((is_stop, data), block=True, timeout=1.0)
                break
            except queue.Full:
                debugger.debug("the queue_sender is full, waiting for put data!")
    else:
        queue_sender.put((is_stop, data), block=block, timeout=timeout)


class Receiver:
    """
    多进程队列的接收端封装，支持自动异常处理。
    当所有sender发送完毕后抛出queue.Empty异常。
    """
    def __init__(self, queue_receiver: mp.Queue, num_sender: int = -1, postprocess=None, logging_freq: int = 1):
        """
        初始化Receiver。
        :param queue_receiver: 接收队列
        :param num_sender: 发送端数量，-1表示不限制
        :param postprocess: 后处理函数
        :param logging_freq: 日志输出频率
        """
        self.queue_receiver = queue_receiver
        self.num_sender = num_sender
        self.postprocess = postprocess
        
        self.logging_freq = logging_freq
        self.logging_idx = 0

        self.stopped = False
        self.stopped_num = 0

    def recv(self):
        """
        从队列接收一条数据，自动处理停止标志。
        :return: 接收到的数据
        :raises queue.Empty: 所有sender均已停止时抛出
        """
        while True:
            try:
                self.logging_idx = (self.logging_idx + 1) % self.logging_freq
                if self.logging_idx % self.logging_freq == 0:
                    debugger.debug(f"current queue_receiver size is {self.queue_receiver.qsize()}")
                is_stop, data = self.queue_receiver.get(timeout=1.0)

                if is_stop:
                    self.stopped_num += 1
                    if self.stopped_num == self.num_sender:
                        debugger.debug("successfully receive all processed data!")
                        self.stopped = True
                    continue

                if self.postprocess is not None:
                    data = self.postprocess(data)
                return data
            
            except queue.Empty:
                if self.stopped:
                    # 只有真正结束的时候才会抛出 queue.Empty 异常
                    raise


def receive_process(queue_receiver, num_sender, postprocess, queue_sender: mp.Queue, logger_file_path=None):
    utils.set_process_logger("debugger", file_path=logger_file_path)
    receiver = Receiver(queue_receiver, num_sender, postprocess)
    while True:
        try:
            if not queue_sender.full():
                data = receiver.recv()
                send_with_stop_flag(queue_sender, False, data)
        except queue.Empty:
            send_with_stop_flag(queue_sender, True, None)
            break
    """
    support postprocess tensor to gpu
    """
    while not queue_sender.empty():
        time.sleep(10)
    time.sleep(10)


class MultiProcessReceiver:
    """
    在新进程中接收数据并进行后处理，适合耗时较长的后处理任务。
    """
    def __init__(self, queue_receiver: mp.Queue, num_sender: int = -1, postprocess=None, retriever_buffer_len=1,
                 receive_process_logger_file_path=None):
        """
        初始化多进程接收器。
        :param queue_receiver: 接收队列
        :param num_sender: 发送端数量
        :param postprocess: 后处理函数
        :param retriever_buffer_len: 内部缓冲区长度
        :param receive_process_logger_file_path: 日志文件路径
        """
        self.queue_retriever: mp.Queue = mp.Queue(maxsize=retriever_buffer_len)
        self.retriever = Receiver(self.queue_retriever, num_sender=1)

        mp.Process(target=receive_process, name="receive_process",
                   args=(queue_receiver, num_sender, postprocess, 
                         self.queue_retriever, 
                         receive_process_logger_file_path),
                   daemon=True).start()

    def recv(self):
        """
        从内部缓冲区接收数据。
        :return: 接收到的数据
        """
        return self.retriever.recv()


@utils.wrap_traceback
def wrapped_func(func: Callable, queue_receiver: mp.Queue, queue_sender: mp.Queue,
                 # 进程的logger信息
                 logger_file_path: Optional[str] = None
                 ):
    utils.set_process_logger("debugger", file_path=logger_file_path)
    if hasattr(func, "init_environment"):
        func.init_environment()
    debugger.debug("start processing !")
    num_processed_data = 0
    receiver = Receiver(queue_receiver, num_sender=1, postprocess=func)
    while True:
        try:
            if not queue_sender.full():
                data = receiver.recv()
                num_processed_data += 1
                debugger.debug(f"successfully processed data count {num_processed_data}!")
                send_with_stop_flag(queue_sender, False, data)
        except queue.Empty:
            send_with_stop_flag(queue_sender, True, None)
            break
    """
    support postprocess tensor to gpu
    """
    while not queue_sender.empty():
        time.sleep(10)
    time.sleep(10)


class MultiProcessJobExecutors:
    """
    多进程任务并发执行与结果收集工具。
    支持将生成器任务分发到多个进程并收集结果。
    """
    def __init__(self,
                 # task args
                 func: Callable,
                 send_generator: Iterator,
                 # 并行进程个数，与每个进程可以提前send的data个数
                 num_process: int,
                 queue_receiver: mp.Queue,  # 外部传入queue_receiver, 如果传入的话，就不开启接收进程与后处理
                 sender_buffer_len: int = 1,
                 # logger args
                 name_prefix: str = "",
                 logger_file_dir: Optional[str] = None,
                 ):
        """
        初始化多进程任务执行器。
        :param func: 处理函数
        :param send_generator: 任务生成器
        :param num_process: 并发进程数
        :param queue_receiver: 结果接收队列
        :param sender_buffer_len: 每个进程的缓冲区长度
        :param name_prefix: 进程名前缀
        :param logger_file_dir: 日志目录
        """
        self.send_generator = send_generator
        self.num_process = num_process
        self.sender_buffer_len = sender_buffer_len
        self.queue_receiver = queue_receiver
        assert self.queue_receiver is not None

        self.queue_senders = []
        for i in range(num_process):
            queue_sender: mp.Queue = mp.Queue(maxsize=self.sender_buffer_len)

            if logger_file_dir is not None:
                logger_file_path = os.path.join(logger_file_dir, f'{name_prefix}-{i}.txt')
            else:
                logger_file_path = None

            mp.Process(name=f"{name_prefix}_{i}",
                       target=wrapped_func,
                       args=(func, queue_sender, self.queue_receiver,
                             logger_file_path), daemon=True).start()

            self.queue_senders.append(queue_sender)

        self.stopped = False

    def start(self):
        """
        启动任务发送线程，将生成器任务分发到各进程。
        """
        threading.Thread(name="sender thread", target=self._sender, daemon=True).start()

    def _sender(self):
        """
        任务发送线程主逻辑。
        """
        debugger.debug("start send data")
        try:
            while True:
                for queue_sender in self.queue_senders:
                    if not queue_sender.full():
                        send_with_stop_flag(queue_sender, False, next(self.send_generator))
        except StopIteration:
            for queue_sender in self.queue_senders:
                send_with_stop_flag(queue_sender, True, None)
            debugger.debug("successfully send all data!")
            self.stopped = True

    
