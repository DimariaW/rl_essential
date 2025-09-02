
from __future__ import annotations

import numpy as np
import torch

from typing import Any
from abc import ABCMeta, abstractmethod

# single thread
torch.set_num_threads(1)

"""
RL智能体基类，定义采样、推理、权重管理等接口。
需子类实现sample、predict等方法，支持多智能体唯一标识。
"""
class Agent(metaclass=ABCMeta):
    """
    RL智能体基类，所有自定义智能体需继承本类。
    定义采样、推理、权重管理等通用接口。
    """
    @abstractmethod
    def sample(self, *args, **kwargs) -> Any:
        """
        智能体采样动作方法，需子类实现。
        :param args: 输入参数
        :param kwargs: 关键字参数
        :return: 采样结果
        """
        ...

    @abstractmethod
    def predict(self, *args, **kwargs) -> Any:
        """
        智能体推理动作方法，需子类实现。
        :param args: 输入参数
        :param kwargs: 关键字参数
        :return: 推理结果
        """
        ...

    def get_weights(self) -> Any:
        """
        获取智能体当前权重。
        :return: 权重内容，格式由具体实现决定
        """
        pass

    def set_weights(self, *args, **kwargs) -> None:
        """
        设置智能体权重。
        :param args: 权重内容
        :param kwargs: 关键字参数
        """
        pass

    @property
    @abstractmethod
    def agent_id(self) -> Any:
        """
        智能体唯一标识，需子类实现。
        :return: 唯一标识内容
        """
        ...