
from __future__ import annotations

import numpy as np
import torch
import torch.multiprocessing as mp 

from abc import ABCMeta, abstractmethod
from typing import Any, Iterable

"""
RL算法基类，支持多进程运行与管理，定义学习主循环、权重管理、模型唯一标识等接口。
提供静态优化器与梯度裁剪工具。
"""
class Algorithm(metaclass=ABCMeta):
    """
    RL算法基类，所有自定义算法需继承本类。
    支持多进程运行，定义学习主循环、权重管理、模型唯一标识等接口。
    """
    @abstractmethod
    def learn(self, *args, **kwargs) -> Any:
        """
        算法主学习循环，需子类实现。
        :param args: 输入参数
        :param kwargs: 关键字参数
        :return: 学习结果或信息
        """
        ...

    def run(self) -> None:
        """
        可选方法：算法在进程中运行时需实现此接口。
        """
        pass

    def start(self, daemon: bool = False) -> None:
        """
        启动算法进程。
        :param daemon: 是否以守护进程方式启动
        """
        self.proc = mp.Process(target=self.run, name='Algorithm', daemon=daemon)
        self.proc.start()
    
    def stop(self) -> None:
        """
        停止算法进程。
        """
        if hasattr(self, 'proc') and self.proc.is_alive():
            self.proc.terminate()
            self.proc.join()

    @abstractmethod
    def get_weights(self) -> Any:
        """
        获取算法当前权重。
        :return: 权重内容，格式由具体实现决定
        """
        ...

    @abstractmethod
    def set_weights(self, *args, **kwargs) -> None:
        """
        设置算法权重。
        :param args: 权重内容
        :param kwargs: 关键字参数
        """
        ...

    @property
    @abstractmethod
    def model_id(self) -> Any:
        """
        获取模型唯一标识。
        :return: 唯一标识内容
        """
        ...

    @staticmethod
    def optimize(optimizer: torch.optim.Optimizer, loss: torch.Tensor) -> None:
        """
        静态方法：执行一次优化器更新。
        :param optimizer: 优化器对象
        :param loss: 损失张量
        """
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    @staticmethod
    def gradient_clip_and_optimize(optimizer: torch.optim.Optimizer, 
                                   loss: torch.Tensor, 
                                   parameters: Iterable[torch.Tensor] | torch.Tensor, 
                                   max_norm: float,
                                   grad_scaler: torch.cuda.amp.grad_scaler.GradScaler | None = None) -> float:
        """
        静态方法：带梯度裁剪的优化器更新，支持AMP混合精度。
        :param optimizer: 优化器对象
        :param loss: 损失张量
        :param parameters: 需裁剪的参数
        :param max_norm: 最大梯度范数
        :param grad_scaler: AMP梯度缩放器（可选）
        :return: 实际裁剪后的梯度范数
        """
        if grad_scaler is None:
            optimizer.zero_grad()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=max_norm)
            optimizer.step()
            return float(norm.item())
        
        optimizer.zero_grad()
        grad_scaler.scale(loss).backward()
        # grad clip and optimize
        grad_scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=max_norm)
        grad_scaler.step(optimizer)
        grad_scaler.update()
        return float(norm.item())
