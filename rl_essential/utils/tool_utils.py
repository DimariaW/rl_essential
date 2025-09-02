"""
动态对象加载与实例化工具，支持通过字符串动态加载Python对象及根据配置字典实例化类。
"""

import importlib
from typing import TypedDict, Any


def load_pyobject(object_name: str) -> Any:
    """
    动态加载Python对象。
    例如 object_name='module.submodule.ClassName'，等价于 from module.submodule import ClassName。
    :param object_name: 对象的完整路径字符串
    :return: 加载得到的对象
    """
    cells = object_name.split('.')
    module = '.'.join(cells[:-1])
    object = cells[-1]
    return getattr(importlib.import_module(module), object)


CfgDict4ClsInstanceBuild = TypedDict("CfgDict4ClsInstanceBuild", cls_name=str)


def get_cls_instance(cfg_dict: CfgDict4ClsInstanceBuild) -> Any:
    """
    根据配置字典动态实例化类。
    :param cfg_dict: 包含'cls_name'和初始化参数的字典
    :return: 实例化后的对象
    """
    # cls
    cls = load_pyobject(object_name=cfg_dict['cls_name'])
    # params
    params = {k: v for k, v in cfg_dict.items()} 
    params.pop("cls_name")
    return cls(**params)
