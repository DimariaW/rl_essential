
import time
import os 
from dataclasses import dataclass
from typing import Literal, Callable

TIME_STAMP = int(time.time())
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))


@dataclass(frozen=True)
class ModelCFG:
    cls_name: str =  "examples.competition_mahjong_ijcai.agent_v2.Unet4Maj"
    checkpoints: Literal[0, 1, 2, 3, 4, 5, 6] = 0


@dataclass(frozen=True)
class LearnerCFG:
    cls_name: str = 'examples.competition_mahjong_ijcai.algorithm.SRPO'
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
    vf: float = 0.1
    ef: float = 0.01
    # grad
    max_grad_norm: float = 8192.
    grad_accumulation_steps: int = 1
    # lr
    lr: float = 1e-4


@dataclass(frozen=True)
class BatchMakerCFG:
    cls_name: str = "examples.competition_mahjong_ijcai.algorithm.BatchMaker4PackedMomentsPostCompress"


@dataclass(frozen=True)
class ReplayBufferServerCFG:
    cls_name: str = "rl_essential.distributed.replay_buffers.MultiProcessReplayBufferServer"
    num_conns_group: int = 4
    maxlen: int = 8192 * 8
    start_sample_size: int = 8192 * 8
    data_reuse: int = 3
    priority_replay: bool = False
    batch_size: int = 8192 * 3
    # batch maker
    num_batch_maker: int = 4
    batch_maker_cfg: BatchMakerCFG = BatchMakerCFG()
    

@dataclass(frozen=True)
class LearnerServerCFG:
    num_cpus: int= 28
    num_gpus: int = 4
    model_cfg: ModelCFG = ModelCFG()
    model_weights_path: str = None 
    cache_intervals: int = 10
    save_intervals: int = 1000
    put_weights_to_ray: bool = True
    num_learners: int = 4
    learner_cfg: LearnerCFG = LearnerCFG() 
    num_replay_buffer_servers: int = 8
    replay_buffer_server_cfg: ReplayBufferServerCFG = ReplayBufferServerCFG() 
    remote_replay_buffer_server: bool = True
    num_cpus_remote_replay_buffer_server: int = 8
    batch_receiver_num: int  = 4
    batch_receiver_num_batch_maker: int = 4


@dataclass(frozen=True)
class ActorCFG:
    cls_name: str = "examples.competition_mahjong_ijcai.actor.Actor"
    model_router_weights_path: str = None
    num_episodes: tuple[int, int] = (1, 1)
    lbd: float = 0.95
    packed_len: int = 1


@dataclass(frozen=True)
class ModelDispatcherCFG:
    num_cpus: int = 20
    num_gpus: int = 1
    sync_weights_ref_time_intervals: int = 3 
    num_actors: int = 1080
    num_threads: int = 16
    actor_cfg: ActorCFG = ActorCFG()
    num_cpus_per_actor: int = 1
    restart_actor_when_actor_died_error: bool = False