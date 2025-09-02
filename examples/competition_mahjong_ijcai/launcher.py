
import os
import sys
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(CURRENT_DIR, "../..")
sys.path.append(BASE_DIR)
sys.path.append(CURRENT_DIR)

import time
import multiprocessing as mp
import ray
from dataclasses import asdict

import rl_essential.distributed as rl_dist

import importlib


if __name__ == "__main__":
    mp.set_start_method("spawn")
    ray.init(address="auto", log_to_driver=False, ignore_reinit_error=True,
        runtime_env={
            "pip": {
                "packages": ["PyMahjongGB"]
                },
            'env_vars': {
                'PYTHONPATH': ":".join([BASE_DIR, CURRENT_DIR]),
                "PIP_INDEX_URL": "https://mirrors.mgr.jjworld.tech/pypi/simple"
                },
        })
    
    #assert sys.argv[1] in ['-c', '--config'], "first argument should be relative config file path"
    #assert sys.argv[3] in ['-n', '--name'], 'second argument should be expert name'
    print(BASE_DIR)
    cfg_module = importlib.import_module('.'.join(sys.argv[1].strip('.py').split('/')))
    learner_server_cfg = getattr(cfg_module, "LearnerServerCFG")()
    model_dispatcher_cfg = getattr(cfg_module, "ModelDispatcherCFG")()

    launcher = rl_dist.LocalLauncher(logger_file_dir=os.path.join(BASE_DIR, f"logs/exp_{sys.argv[2]}_{int(time.time())}"))
    
    launcher.create_learner_server(**asdict(learner_server_cfg))
    time.sleep(1)

    launcher.create_model_dispatcher(**asdict(model_dispatcher_cfg))

    while True:
        pass