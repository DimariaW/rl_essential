"""
third-party dependence:
- termcolor
- torch
- numpy
"""

from .queue_communicator import PickledConnection,  send_recv, connect_socket_connection, QueueCommunicator
from .job_executor import send_with_stop_flag, Receiver, MultiProcessReceiver, MultiProcessJobExecutors


__all__ = ["PickledConnection", "send_recv", "connect_socket_connection", "QueueCommunicator",
           "send_with_stop_flag", "Receiver", "MultiProcessReceiver", "MultiProcessJobExecutors"]


"""
queue_communicator
- main thread
- thread1: keep accept connections, server conn set timeout, however actor conn do not set timeout.
- thread2: keep send data from output_queue
- thread3: keep receive data to input_queue
"""

"""
job_executor
define queue communication stardard between processes in single machine
"""