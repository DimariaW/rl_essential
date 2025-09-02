
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from collections import OrderedDict

from abc import ABCMeta, abstractmethod
from collections.abc import Mapping
from typing import Any

"""
RL模型基类，继承自torch.nn.Module，定义所有RL模型的基础接口，包括权重同步、导入导出等。
需子类实现forward等核心方法，支持分布式权重管理。
"""
class Model(nn.Module, metaclass=ABCMeta):
    """
    RL模型基类，所有自定义RL模型需继承本类。
    主要提供权重同步、导入导出等通用功能。
    """
    def __init__(self, name: str = "model"):
        """
        初始化模型。
        :param name: 模型名称，便于标识和管理。
        """
        super().__init__()
        self.name = name

    @abstractmethod
    def forward(self, *args, **kwargs) -> Any:
        """
        前向推理方法，需子类实现。
        :param args: 输入参数
        :param kwargs: 关键字参数
        :return: 推理结果
        """
        ...

    def sync_weights_to(self, target_model: "Model", decay=0.0) -> None:
        """
        将当前模型权重同步到目标模型，可选软更新。
        :param target_model: 目标模型，需与当前模型同类型且在同一设备
        :param decay: 软更新系数，0为直接覆盖，>0为部分融合
        """
        assert isinstance(target_model, type(self))
        target_vars = target_model.state_dict()
        for name, var in self.state_dict().items():
            target_vars[name].data.copy_(decay * target_vars[name].data +
                                         (1 - decay) * var.data)

    def get_weights(self) -> Mapping[str, np.ndarray]:
        """
        导出模型权重为numpy格式，便于跨进程/跨设备传递。
        :return: 权重字典，key为参数名，value为numpy数组
        """
        weights = self.state_dict()
        for key in weights.keys():
            weights[key] = weights[key].cpu().numpy()
        return weights

    def set_weights(self, weights: Mapping[str, np.ndarray]) -> None:
        """
        加载numpy格式的权重到当前模型。
        :param weights: 权重字典，key为参数名，value为numpy数组
        """
        new_weights = OrderedDict()
        for key in weights.keys():
            new_weights[key] = torch.from_numpy(weights[key].copy())
        self.load_state_dict(new_weights)
    
    def get_onnx_weights(self) -> bytes:
        """
        导出ONNX格式权重，需子类实现。
        :return: ONNX权重的二进制数据
        """
        return b''