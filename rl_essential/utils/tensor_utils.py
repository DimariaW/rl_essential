"""
张量与numpy数据互转、批量处理等工具函数，支持多类型数据的高效转换与批量化操作。
"""
from __future__ import annotations

import numpy as np
import torch

from typing import Any, Union, Optional
from collections.abc import Sequence, Mapping


def to_tensor(x: Union[Sequence, Mapping, np.ndarray, torch.Tensor, Any], convert16_to_32: bool = False,
              device: torch.device = torch.device("cpu"), pin_memory: bool = False, share_memory: bool = False,
              unsqueeze: Optional[int] = None,
              squeeze: Optional[int] = None)\
                -> Union[list, dict, torch.Tensor]:
    """
    将任意数组、序列、映射等数据结构递归转换为PyTorch张量，并可指定设备、类型、内存属性。
    支持批量、嵌套结构的高效转换。
    :param x: 输入数据（可为单个、序列、字典、numpy数组、张量等）
    :param convert16_to_32: 是否将float16强制转为float32
    :param device: 目标设备
    :param pin_memory: 是否使用锁页内存
    :param share_memory: 是否使用共享内存
    :param unsqueeze: 指定维度扩展
    :param squeeze: 指定维度压缩
    :return: 转换后的张量、列表或字典
    """
    if isinstance(x, Sequence):
        return list(to_tensor(xx, convert16_to_32, device, pin_memory, share_memory, unsqueeze, squeeze) for xx in x)

    elif isinstance(x, Mapping):
        return dict((key, to_tensor(xx, convert16_to_32, device, pin_memory, share_memory, unsqueeze, squeeze)) for
                    key, xx in x.items())

    else:
        # convert to tensor
        if not isinstance(x, torch.Tensor):
            if isinstance(x, np.ndarray):
                x = torch.from_numpy(x)
            else:
                x = torch.tensor(x)
        # convert type, device
        if x.dtype in [torch.int32, torch.int64]:
            if pin_memory:
                x = x.type(torch.int64).pin_memory().to(device)
            else:
                x = x.type(torch.int64).to(device)
        elif x.dtype == torch.bool:
            if pin_memory:
                x = x.type(torch.bool).pin_memory().to(device)
            else:
                x = x.type(torch.bool).to(device)
        elif x.dtype == torch.float16 and not convert16_to_32:
            if pin_memory:
                x = x.type(torch.float16).pin_memory().to(device)
            else:
                x = x.type(torch.float16).to(device)
        else:
            if pin_memory:
                x = x.type(torch.float32).pin_memory().to(device)
            else:
                x = x.type(torch.float32).to(device)
        # share memory
        if share_memory:
            x.share_memory_()
        # unsqueeze, squeeze
        if unsqueeze is not None:
            x = x.unsqueeze(unsqueeze)
        if squeeze is not None:
            x = x.squeeze(squeeze)
        return x


def to_numpy(x: Union[Sequence, Mapping, np.ndarray, torch.Tensor, Any],
             unsqueeze: Optional[int] = None,
             squeeze: Optional[int] = None) -> Union[list, dict, np.ndarray]:
    """
    将张量、序列、映射等递归转换为numpy数组，支持批量和嵌套结构。
    :param x: 输入数据（张量、序列、字典、numpy数组等）
    :param unsqueeze: 指定维度扩展
    :param squeeze: 指定维度压缩
    :return: 转换后的numpy数组、列表或字典
    """

    if isinstance(x, Sequence):
        return list(to_numpy(xx, unsqueeze, squeeze) for xx in x)

    elif isinstance(x, Mapping):
        return dict((key, to_numpy(xx, unsqueeze, squeeze)) for
                    key, xx in x.items())

    else:
        # convert to array
        if not isinstance(x, np.ndarray):
            if isinstance(x, torch.Tensor):
                x = x.cpu().numpy()
            else:
                x = np.array(x)
        # convert type
        if x.dtype in [np.int32, np.int64]:
            x = x.astype(np.int64)
        elif x.dtype == np.dtype('bool'):
            x = x.astype('bool')
        elif x.dtype == np.float16:
            x = x.astype(np.float16)
        else:
            x = x.astype(np.float32)
        # unsqueeze, squeeze
        if unsqueeze is not None:
            x = np.expand_dims(x, unsqueeze)
        if squeeze is not None:
            x = x.squeeze(squeeze)
        return x


def get_element_from_batch(x: Union[Sequence, Mapping,
                                    np.ndarray, torch.Tensor],
                           index: Union[int, list[int], tuple[int]] = 0,
                           axis=0)\
                            -> Union[list, dict, np.ndarray, torch.Tensor]:
    """
    从批量数据结构中按指定索引和轴提取元素，支持嵌套结构。
    :param x: 批量数据（张量、数组、序列、字典等）
    :param index: 索引或索引列表
    :param axis: 轴（0为batch，1为time）
    :return: 提取的元素，结构与输入一致
    """
    assert axis in [0, 1]
    # currently only support batch_axis or time axis, do not support any axis

    if isinstance(x, (np.ndarray, torch.Tensor)):
        return x[index] if axis == 0 else x[:, index]

    elif isinstance(x, Sequence):
        return list(get_element_from_batch(xx, index, axis) for xx in x)

    elif isinstance(x, Mapping):
        return dict((key, get_element_from_batch(xx, index, axis)) for
                    key, xx in x.items())

    else:
        raise NotImplementedError(f"do not support"
                                  f"get element from type: {type(x)}")


def get_batch_size(x: Union[Sequence, Mapping, np.ndarray, torch.Tensor],
                   axis=0) -> int:
    """
    获取批量数据的batch维度大小，支持嵌套结构。
    :param x: 批量数据（张量、数组、序列、字典等）
    :param axis: 轴（默认0）
    :return: 批量大小
    """
    if isinstance(x, (np.ndarray, torch.Tensor)):
        return x.shape[axis]

    elif isinstance(x, Sequence):
        return get_batch_size(x[0], axis)

    elif isinstance(x, Mapping):
        return get_batch_size(next(iter(x.values())), axis)

    else:
        raise NotImplementedError(f"do not support"
                                  f"get element from type: {type(x)}")


def batchify(x: Sequence,
             unsqueeze: Optional[int] = 0) -> Union[list, dict, np.ndarray]:
    """
    将一组同结构数据批量化为单一结构（如堆叠为数组/张量），支持嵌套结构。
    :param x: 输入序列
    :param unsqueeze: 是否扩展新维度
    :return: 批量化后的数据
    """
    if isinstance(x[0], Sequence):
        temp = []
        for xx in zip(*x):
            temp.append(batchify(xx, unsqueeze))
        return temp

    elif isinstance(x[0], Mapping):
        temp2 = {}
        for key in x[0].keys():
            values = [xx[key] for xx in x]
            temp2[key] = batchify(values, unsqueeze)
        return temp2

    elif isinstance(x[0], np.ndarray):
        if unsqueeze is not None:
            return np.stack(x, axis=0)
        else:
            return np.concatenate(x, axis=0)

    else:
        if unsqueeze is None:
            raise ValueError(f"there are unbatchified dtype {type(x[0])}")
        else:
            return np.array(x)


def batchify_tensor(x: Sequence,
                    device: torch.device = torch.device("cpu"),
                    unsqueeze: Optional[int] = 0) -> Union[list, dict, np.ndarray]:
    """
    将一组张量批量化为单一张量，支持嵌套结构，并可指定目标设备。
    :param x: 输入张量序列
    :param device: 目标设备
    :param unsqueeze: 是否扩展新维度
    :return: 批量化后的张量、列表或字典
    """
    if isinstance(x[0], Sequence):
        temp = []
        for xx in zip(*x):
            temp.append(batchify_tensor(xx, unsqueeze))
        return temp

    elif isinstance(x[0], Mapping):
        temp2 = {}
        for key in x[0].keys():
            values = [xx[key] for xx in x]
            temp2[key] = batchify_tensor(values, unsqueeze)
        return temp2

    elif isinstance(x[0], torch.Tensor):
        if unsqueeze is not None:
            ret: torch.Tensor = torch.stack(x, axis=0)
        else:
            ret: torch.Tensor = torch.concatenate(x, axis=0)
        
        # convert type, device
        if ret.dtype in [torch.int32, torch.int64]:
            ret = ret.type(torch.int64).to(device)
        elif ret.dtype == torch.bool:
            ret = ret.type(torch.bool).to(device)
        else:
            ret = ret.type(torch.float32).to(device)
    else:
        if unsqueeze is None:
            raise ValueError(f"there are unbatchified dtype {type(x[0])}")
        else:
            ret = torch.tensor(x)
        
        # convert type, device
        if ret.dtype in [torch.int32, torch.int64]:
            ret = ret.type(torch.int64).to(device)
        elif ret.dtype == torch.bool:
            ret = ret.type(torch.bool).to(device)
        else:
            ret = ret.type(torch.float32).to(device)