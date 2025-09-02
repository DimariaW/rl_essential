
from __future__ import annotations

import numpy as np
import torch.multiprocessing as mp 

from typing import Any
from abc import ABCMeta, abstractmethod


"""
经验回放缓冲区基类，支持多进程运行，定义经验缓存与采样等接口。
需子类实现cache、sample等方法，支持进程化管理。
"""
class ReplayBuffer(metaclass=ABCMeta):
    """
    经验回放缓冲区基类，所有自定义回放缓冲区需继承本类。
    支持多进程运行，定义经验缓存与采样等通用接口。
    """
    @abstractmethod
    def cache(self, *args, **kwargs) -> Any:
        """
        缓存经验数据，需子类实现。
        :param args: 经验内容
        :param kwargs: 关键字参数
        :return: 操作结果或信息
        """
        ...
    
    @abstractmethod
    def sample(self, *args, **kwargs) -> Any:
        """
        采样经验数据，需子类实现。
        :param args: 采样参数
        :param kwargs: 关键字参数
        :return: 采样结果
        """
        ...

    def run(self) -> None:
        """
        可选方法：回放缓冲区在进程中运行时需实现此接口。
        """
        pass
    
    def start(self, daemon: bool = False):
        """
        启动回放缓冲区进程。
        :param daemon: 是否以守护进程方式启动
        """
        self.proc = mp.Process(target=self.run, name='ReplayBuffer', daemon=daemon)
        self.proc.start()
    
    def stop(self) -> None:
        """
        停止回放缓冲区进程。
        """
        if hasattr(self, 'proc') and self.proc.is_alive():
            self.proc.terminate()
            self.proc.join()