
import time
import os 
from dataclasses import dataclass
from typing import Literal, Callable

TIME_STAMP = int(time.time())
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))


@dataclass(frozen=True)
class ModelCFG:
    cls_name: str =  "examples.competition_mahjong_aaamas.models.Unet4Maj"
    in_length: int = 34
    in_channels: int = 29
    n: int = 2
    m: int = 1
    n_channels: int = 128
    m_channels: int = 160
    num_groups: int = 8
    out_channels: int = 128
    num_actions: int = 38
    checkpoints: Literal[0, 1, 2, 3, 4, 5, 6] = 5


@dataclass(frozen=True)
class LearnerCFG:
    cls_name: str = 'examples.competition_mahjong_aaamas.algorithms.SRPO'
   # receiver
    num_receiver_process: int = 1
    # forward
    use_amp: bool = True
    # actor loss parameters
    rho_epsilon: float = 0.2
    rho_eta: float = 2.0
    threshold: float = 8.0
    mix_random_ratio: float = 0.0
    temperature: float = 1.
    hedge_coef: float = 1.0
    # vf, ef
    vf: float = 1.0
    ef: float = 0.01
    # grad
    max_grad_norm: float = 8192.
    grad_accumulation_steps: int = 1
    # lr
    lr: float = 2.5e-4


@dataclass(frozen=True)
class BatchMakerCFG:
    cls_name: str = "rl_essential.distributed.replay_buffers.BatchMaker4PackedMomentsPostCompress"


@dataclass(frozen=True)
class ReplayBufferServerCFG:
    cls_name: str = "rl_essential.distributed.replay_buffers.MultiProcessReplayBufferServer"
    num_conns_group: int = 4
    maxlen: int = 8192 * 8
    start_sample_size: int = 8192 * 8
    data_reuse: int = 1
    priority_replay: bool = False
    batch_size: int = 8192 * 3
    # batch maker
    num_batch_maker: int = 1
    batch_maker_cfg: BatchMakerCFG = BatchMakerCFG()
    

@dataclass(frozen=True)
class LearnerServerCFG:
    num_cpus: int= 20
    num_gpus: int = 1
    model_cfg: ModelCFG = ModelCFG()
    model_weights_path: str = None 
    cache_intervals: int = 10
    save_intervals: int = 1000
    put_weights_to_ray: bool = True
    num_learners: int = 1
    learner_cfg: LearnerCFG = LearnerCFG() 
    num_replay_buffer_servers: int = 16
    replay_buffer_server_cfg: ReplayBufferServerCFG = ReplayBufferServerCFG() 
    remote_replay_buffer_server: bool = True
    num_cpus_remote_replay_buffer_server: int = 4
    batch_receiver_num: int  = 1
    batch_receiver_num_batch_maker: int = 1


@dataclass(frozen=True)
class EnvCFG:
    cls_name: str = 'examples.competition_mahjong_aaamas.env_wrapper.EnvMahjong'
    

@dataclass(frozen=True)
class AgentCFG:
    cls_name: str = 'examples.competition_mahjong_aaamas.agents.Agent'
    model: ModelCFG = ModelCFG()
   

@dataclass(frozen=True)
class ActorCFG:
    cls_name: str = "examples.competition_mahjong_aaamas.actors.Actor"
    env_cfg: EnvCFG = EnvCFG()
    agent_cfg: AgentCFG = AgentCFG()
    num_episodes: tuple[int, int] = (4, 6)
    lbd: float = 0.95
    packed_len: int = 1


@dataclass(frozen=True)
class ModelDispatcherCFG:
    num_cpus: int = 4
    num_gpus: int = 0 
    sync_weights_ref_time_intervals: int = 3 
    num_actors: int = 920
    num_threads: int = 8 
    actor_cfg: ActorCFG = ActorCFG()
    num_cpus_per_actor: int = 1
    restart_actor_when_actor_died_error: bool = False