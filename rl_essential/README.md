# rl_essential

`rl_essential` 是一个标准的分布式强化学习（RL）框架，旨在高效、灵活地支持大规模分布式 RL 任务。框架结构清晰，模块分工明确，便于扩展和维护。主要包括四大模块：

- `base`：定义 RL 中的核心抽象组件
- `connection`：进程间与分布式通信接口
- `distributed`：分布式训练与调度的上层实现
- `utils`：常用工具函数与辅助功能

---

## 目录结构

```
rl_essential/
    base/           # RL核心组件抽象
    connection/     # 通信与进程管理
    distributed/    # 分布式训练与调度
    utils/          # 工具函数
```

---

## 1. base 模块 —— RL核心组件

该模块定义了 RL 框架中最基础的四大核心抽象：

- **Model** (`model.py`)
  - 继承自 `torch.nn.Module`，定义了所有 RL 模型的基础接口。
  - 主要方法：
    - `forward`：前向推理，需子类实现。
    - `sync_weights_to`：权重同步，支持软更新。
    - `get_weights`/`set_weights`：权重的导出与加载，支持 numpy 格式。
    - `get_onnx_weights`：导出 ONNX 权重（需子类实现）。

- **Agent** (`agent.py`)
  - RL 智能体的基础抽象，定义了采样、推理、权重管理等接口。
  - 主要方法：
    - `sample`：采样动作，需子类实现。
    - `predict`：推理动作，需子类实现。
    - `get_weights`/`set_weights`：权重管理。
    - `agent_id`：智能体唯一标识。

- **Algorithm** (`algorithm.py`)
  - RL 算法的基础抽象，支持多进程运行。
  - 主要方法：
    - `learn`：学习主循环，需子类实现。
    - `run`/`start`/`stop`：进程化运行与管理。
    - `get_weights`/`set_weights`：权重管理。
    - `model_id`：模型唯一标识。
    - 静态方法 `optimize`、`gradient_clip_and_optimize`：优化器与梯度裁剪工具。

- **ReplayBuffer** (`replay.py`)
  - 经验回放缓冲区的基础抽象，支持多进程运行。
  - 主要方法：
    - `cache`：缓存经验，需子类实现。
    - `sample`：采样经验，需子类实现。
    - `run`/`start`/`stop`：进程化运行与管理。

---

## 2. connection 模块 —— 通信与进程管理

该模块负责进程间、节点间的高效通信，支持 socket 和多进程队列两种机制。

- **queue_communicator.py**
  - 实现基于 socket 的 Pickle 序列化通信（`PickledConnection`），支持同步/异步多连接管理（`QueueCommunicator`）。
  - 支持自动重连、断线检测、消息队列缓冲、线程化收发等。
  - 提供 `send_recv`、`connect_socket_connection` 等辅助函数。

- **job_executor.py**
  - 封装多进程队列通信协议，支持带停止标志的安全数据传输。
  - 主要类：
    - `Receiver`：多进程队列的接收端封装，支持自动异常处理。
    - `MultiProcessReceiver`：支持耗时后处理的多进程数据接收。
    - `MultiProcessJobExecutors`：多进程任务并发执行与结果收集。
  - 提供 `send_with_stop_flag` 等安全通信工具。

- **__init__.py**
  - 汇总导出所有通信相关接口，便于上层模块统一调用。

---

## 3. distributed 模块 —— 分布式训练与调度

该模块实现了分布式 RL 的上层逻辑，包括多机多卡的训练调度、经验回放、采样等。

- **coordinators.py**
  - 分布式训练的核心调度器，主要类：
    - `LearnerServer`：管理多个学习器进程、模型权重同步、经验回放服务器等。
    - `ReplayBufferServer`：分布式经验回放服务器，支持本地与远程部署。
    - `ModelDispatcher`：模型权重分发与采样任务调度。
    - `InfoWriter`：采样信息写入 tensorboard。
    - `LocalLauncher`：本地多进程/多节点启动器。
  - 支持 Ray、PyTorch 多进程、socket 等多种分布式通信方式。

- **algorithms.py**
  - 分布式 RL 算法实现，支持 DDP（分布式数据并行）、AMP（自动混合精度）、多进程 batch 接收等。
  - 主要类：
    - `Algorithm`：继承自 base.Algorithm，扩展分布式训练相关功能。
    - `ToDevice`：数据迁移与共享内存工具。

- **replay_buffers.py**
  - 分布式经验回放缓冲区实现，支持多进程、优先级采样、批量生成等。
  - 主要类：
    - `MultiProcessReplayBuffer`：多进程经验回放。
    - `MultiProcessReplayBufferServer`：经验回放服务器。
    - `BatchReceiverServer`：批量数据接收服务器。
    - 多种 `BatchMaker` 类：支持不同数据压缩与打包策略。

- **actors.py**
  - 分布式采样器实现，支持单/多学习器采样、数据压缩与打包。
  - 主要类：
    - `Actor4Sample`：单学习器采样器。
    - `Actor4Sample_Multi_Learner`：多学习器采样器。

---

## 4. utils 模块 —— 工具函数

该模块提供了丰富的工具函数，支持日志、张量处理、动态对象加载等。

- **logging_utils.py**
  - 日志管理与异常追踪工具。
  - 主要函数/类：
    - `set_process_logger`：多进程安全日志初始化，支持彩色/文件输出。
    - `wrap_traceback`：异常自动捕获与日志记录装饰器。
    - `wrap_logging_time`/`LoggingTimeContext`：函数/代码块耗时统计。
    - `remove_dir_recursively`：递归删除目录。

- **tensor_utils.py**
  - 张量与 numpy 数据互转、批量处理等。
  - 主要函数：
    - `to_tensor`/`to_numpy`：多类型数据与张量/数组互转。
    - `get_element_from_batch`/`get_batch_size`：批量数据操作。
    - `batchify`/`batchify_tensor`：批量化处理。

- **tool_utils.py**
  - 动态对象加载与实例化工具。
  - 主要函数：
    - `load_pyobject`：通过字符串动态加载 Python 对象。
    - `get_cls_instance`：根据配置字典动态实例化类。

- **__init__.py**
  - 汇总导出所有工具函数，便于统一调用。

---

## 依赖

- torch
- numpy
- ray
- termcolor
- tensorboardX

---

## 典型用法

1. **自定义 RL 组件**：继承 `base` 模块的抽象类，实现自定义的模型、智能体、算法、回放缓冲区。
2. **分布式训练**：通过 `distributed` 模块的调度器和采样器，快速搭建分布式 RL 系统。
3. **高效通信**：利用 `connection` 模块实现多进程/多机间高效数据传输。
4. **工具函数**：使用 `utils` 模块简化日志、张量、对象管理等常见任务。

---

如需进一步了解每个类和函数的详细用法，请参考各模块源码和注释。

---
