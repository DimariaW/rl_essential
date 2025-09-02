
import numpy as np
import ray
import pickle
import zlib
import random
from collections.abc import Mapping, Iterable

from .. import utils as rl_utils
from .. import connection as rl_conn


class Actor4Sample:
    """
    分布式采样器，支持单学习器采样、数据压缩与打包。
    """
    def __init__(self, addresses: dict[str, tuple[str, int]], packed_len: int = 1):
        """
        初始化采样器。
        :param addresses: 学习器地址字典
        :param packed_len: 打包长度
        """
        rl_utils.set_process_logger("debugger")
        assert len(addresses) == 1, "Actor4Sample only support one learner"
        self.name = list(addresses.keys())[0]
        self.conns = {name: rl_conn.connect_socket_connection(address[0], address[1]) for name, address in addresses.items()}
        self.packed_len = packed_len
        
    def act(self, model_id_weights: dict[str, tuple[tuple[str, int], ray.ObjectRef]]) -> dict[str, float]:
        """
        根据模型权重采样并发送打包数据。
        :param model_id_weights: {agent_id: ((模型名, 索引), 权重ref)}
        :return: 采样信息字典
        """
        assert len(model_id_weights) == 1, "Actor4Sample only support one learner"
        _model_id_weights = list(model_id_weights.values())[0]

        moms, sample_info_dict = self.sample(_model_id_weights)
        random.shuffle(moms)
        packed_moms = []
        for i in range(0, len(moms), self.packed_len):
            if i+self.packed_len <= len(moms):
                packed_moms.append(zlib.compress(pickle.dumps(moms[i:i+self.packed_len])))
            else:
                packed_moms.append(zlib.compress(pickle.dumps(moms[len(moms)-self.packed_len:len(moms)])))
        self.conns[self.name].send([(model_id_weights[self.name][0][1], pm) for pm in packed_moms])
        return sample_info_dict
    
    def sample(self, model_id_weights: tuple[tuple[str, int], ray.ObjectRef]) -> tuple[list[Iterable], dict[str, float]]:
        """
        采样方法，需子类实现。
        :param model_id_weights: ((模型名, 索引), 权重ref)
        :return: (采样片段列表, 采样信息字典)
        """
        raise NotImplementedError


class Actor4Sample_Multi_Learner:
    """
    分布式采样器，支持多学习器采样、数据压缩与打包。
    """
    def __init__(self, addresses: dict[str, tuple[str, int]], packed_len: int = 1):
        """
        初始化多学习器采样器。
        :param addresses: 学习器地址字典
        :param packed_len: 打包长度
        """
        rl_utils.set_process_logger("debugger")
        self.conns = {name: rl_conn.connect_socket_connection(address[0], address[1]) for name, address in addresses.items()}
        self.packed_len = packed_len
        
    def act(self, model_id_weights: dict[str, tuple[tuple[str, int], ray.ObjectRef]]) -> dict[str, float]:
        """
        根据多个学习器的权重采样并发送打包数据。
        :param model_id_weights: {agent_id: ((模型名, 索引), 权重ref)}
        :return: 采样信息字典
        """
        moms_dict, sample_info_dict = self.sample(model_id_weights)
        for name, moms in moms_dict.items():
            random.shuffle(moms)
            packed_moms = []
            for i in range(0, len(moms), self.packed_len):
                if i+self.packed_len <= len(moms):
                    packed_moms.append(zlib.compress(pickle.dumps(moms[i:i+self.packed_len])))
                else:
                    packed_moms.append(zlib.compress(pickle.dumps(moms[len(moms)-self.packed_len:len(moms)])))
            self.conns[name].send([(model_id_weights[name][0][1], pm) for pm in packed_moms])
        return sample_info_dict
    
    def sample(self, model_id_weights: dict[str, tuple[tuple[str, int], ray.ObjectRef]]) -> tuple[dict[str, list[Iterable]], dict[str, float]]:
        """
        多学习器采样方法，需子类实现。
        :param model_id_weights: {agent_id: ((模型名, 索引), 权重ref)}
        :return: (采样片段字典, 采样信息字典)
        """
        raise NotImplementedError
