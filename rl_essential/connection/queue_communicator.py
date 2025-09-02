"""
基于socket的Pickle序列化通信实现，支持多连接管理、自动重连、断线检测、消息队列缓冲等。
提供PickledConnection、QueueCommunicator等核心类及辅助函数。
"""
import io
import struct
import socket
import pickle
import threading
import queue
import select

from typing import Tuple, Any

import logging
from .. import utils

debugger = logging.getLogger("debugger")


class PickledConnection:
    """
    基于socket的pickle序列化连接封装，支持发送和接收任意Python对象。
    """
    def __init__(self, conn: socket.socket, timeout=None):
        """
        初始化连接。
        :param conn: socket对象
        :param timeout: 超时时间
        """
        self.conn = conn
        self.conn.settimeout(timeout)

    def __del__(self):
        """
        析构函数，自动关闭连接。
        """
        self.close()

    def close(self):
        """
        关闭socket连接。
        """
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def fileno(self):
        """
        获取底层socket的文件描述符。
        :return: 文件描述符
        """
        if self.conn is None:
            raise RuntimeError("Connection is closed.")
        return self.conn.fileno()

    def _recv(self, size):
        """
        接收指定字节数的数据。
        :param size: 需要接收的字节数
        :return: BytesIO对象
        """
        if self.conn is None:
            raise RuntimeError("Connection is closed.")
        buf = io.BytesIO()
        while size > 0:
            chunk = self.conn.recv(size)
            if len(chunk) == 0:
                raise ConnectionResetError
            size -= len(chunk)
            buf.write(chunk)
        return buf

    def recv(self):
        """
        接收一个完整的pickle序列化对象。
        :return: 反序列化后的Python对象
        """
        buf = self._recv(4)
        size, = struct.unpack("!i", buf.getvalue())
        buf = self._recv(size)
        return pickle.loads(buf.getvalue())

    def _send(self, buf):
        """
        发送原始字节流。
        :param buf: 字节流
        """
        if self.conn is None:
            raise RuntimeError("Connection is closed.")
        size = len(buf)
        while size > 0:
            n = self.conn.send(buf)
            size -= n
            buf = buf[n:]

    def send(self, msg):
        """
        发送一个pickle序列化对象。
        :param msg: 任意Python对象
        """
        buf = pickle.dumps(msg)
        n = len(buf)
        header = struct.pack("!i", n)
        if n > 16384:
            chunks = [header, buf]
        elif n > 0:
            chunks = [header + buf]
        else:
            chunks = [header]
        for chunk in chunks:
            self._send(chunk)


@utils.wrap_traceback
def send_recv(conn: PickledConnection, sdata: Tuple[str, Any]) -> Tuple[str, Any]:  # sdata (cmd, args or data)
    conn.send(sdata)
    rdata = conn.recv()
    return rdata


def open_socket_connection(port, reuse=False):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(
        socket.SOL_SOCKET, socket.SO_REUSEADDR,
        sock.getsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR) | 1
    )
    ip = socket.gethostbyname(socket.gethostname())
    sock.bind((ip, int(port)))
    debugger.info(f"successfully bind {ip}:{port}")
    return sock


def listen_socket_connections(n, port):
    sock = open_socket_connection(port)
    sock.listen(n)
    return [accept_socket_connection(sock) for _ in range(n)]


def accept_socket_connection(sock):
    try:
        conn, _ = sock.accept()
        return PickledConnection(conn, timeout=3)
    except socket.timeout:
        return None


def accept_socket_connections(port, timeout=None, maxsize=99999):
    sock = open_socket_connection(port)
    sock.listen(maxsize)
    sock.settimeout(timeout)
    cnt = 0
    while cnt < maxsize:
        conn = accept_socket_connection(sock)
        if conn is not None:
            cnt += 1
        yield conn


def connect_socket_connection(host, port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.connect((host, int(port)))
    except ConnectionRefusedError as exception:
        debugger.critical('failed to connect %s %d' % (host, port))
        raise exception
    return PickledConnection(sock)


class QueueCommunicatorBase:
    """
    多连接组的队列通信基类，支持多线程收发、连接管理。
    """
    def __init__(self, num_conns_group = 1):
        """
        初始化通信器。
        :param num_conns_group: 连接组数量
        """
        self.input_queue = queue.Queue(maxsize=8)
        self.output_queue = queue.Queue(maxsize=8)
        self.conns_group: list[set[PickledConnection]] = [set() for _ in range(num_conns_group)]
        threading.Thread(target=self._send_thread, daemon=True).start()
        for i in range(num_conns_group):
            threading.Thread(target=self._recv_thread, args=(i,), daemon=True).start()

    def connection_count(self, i:int):
        """
        获取第i组的连接数。
        :param i: 组索引
        :return: 连接数量
        """
        return len(self.conns_group[i])

    def recv(self, timeout=None) -> Tuple[PickledConnection, int, Any]:
        """
        从输入队列获取一条消息。
        :param timeout: 超时时间
        :return: (连接对象, 组索引, 数据)
        """
        return self.input_queue.get(timeout=timeout)

    def send(self, conn: PickledConnection, i :int, send_data: Any):
        """
        向指定连接和组发送数据。
        :param conn: 目标连接
        :param i: 组索引
        :param send_data: 发送的数据
        """
        while True:
            try:
                self.output_queue.put((conn, i, send_data), timeout=0.1)
                break
            except queue.Full:
                debugger.debug("the message queue used to send data is full!")

    def add_connection(self, conn, i: int):
        """
        向第i组添加一个连接。
        :param conn: 连接对象
        :param i: 组索引
        """
        self.conns_group[i].add(conn)

    def disconnect(self, conn, i: int):
        """
        断开并移除第i组的指定连接。
        :param conn: 连接对象
        :param i: 组索引
        """
        conn.close()
        self.conns_group[i].discard(conn)
        debugger.info(f'disconnected one connection, current connection num is {self.connection_count(i)}')

    def _send_thread(self):
        while True:
            conn, i, send_data = self.output_queue.get()
            try:
                conn.send(send_data)
            except ConnectionResetError:
                self.disconnect(conn, i)
            except BrokenPipeError:
                self.disconnect(conn, i)
            except TimeoutError:
                self.disconnect(conn, i)
            except pickle.PickleError:
                self.disconnect(conn, i)
            except Exception:
                self.disconnect(conn, i)
                continue

    def _recv_thread(self, i):
        conns_set = self.conns_group[i]
        while True:
            if len(conns_set) == 0:
                continue
            conns, _, _ = select.select(list(conns_set), [], [], 0.03)
            for conn in conns:
                try:
                    recv_data = conn.recv()
                except ConnectionResetError:
                    self.disconnect(conn, i)
                    continue
                except EOFError:
                    self.disconnect(conn, i)
                    continue
                except TimeoutError:
                    self.disconnect(conn, i)
                    continue
                except pickle.PickleError:
                    self.disconnect(conn, i)
                    continue
                except Exception:
                    self.disconnect(conn, i)
                    continue

                while True:
                    try:
                        self.input_queue.put((conn, i, recv_data), timeout=0.1)
                        break
                    except queue.Full:
                        debugger.debug("this process cannot consume some manny actor, the message queue is full")


class QueueCommunicator(QueueCommunicatorBase):
    def __init__(self, port: int, num_conns_group: int = 1, num_client: int | None = None):
        """
        :param port: 指定服务器端口
        :param num_client: 指定连接的actor个数, 若异步模式此参数无意义, 若同步模式此参数表示需要等待actor_num个连接
        """
        super().__init__(num_conns_group)
        self.port = port
        self.num_client = num_client

    def run(self):
        """
        异步模式
        """
        def worker_server(port):
            debugger.info('preparing bind port: %d' % port)
            conn_acceptor = accept_socket_connections(port=port, maxsize=9999)
            while True:
                conn = next(conn_acceptor)
                target_conns_group, target_conns_num = 0, len(self.conns_group[0])
                for i in range(1, len(self.conns_group)):
                    if len(self.conns_group[i]) < target_conns_num:
                        target_conns_group = i
                        target_conns_num = len(self.conns_group[i])
                self.add_connection(conn, target_conns_group)
                debugger.info(f"{target_conns_group} total connection count now is {self.connection_count(target_conns_group)}")

        threading.Thread(name="add_connection", target=worker_server, args=(self.port,), daemon=True).start()

    def run_sync(self):
        """
        同步, 堵塞直到所有actor建立连接
        """
        if self.num_client is None:
            raise ValueError("sync version requires known number of client")

        debugger.info('preparing bind port: %d' % self.port)
        conn_acceptor = accept_socket_connections(port=self.port, maxsize=self.num_client)
        while True:
            try:
                conn = next(conn_acceptor)
                target_conns_group, target_conns_num = 0, len(self.conns_group[0])
                for i in range(1, len(self.conns_group)):
                    if len(self.conns_group[i]) < target_conns_num:
                        target_conns_group = i
                        target_conns_num = len(self.conns_group[i])
                self.add_connection(conn, target_conns_group)
                debugger.info(f"{target_conns_group} total connection count now is {self.connection_count(target_conns_group)}")
            except StopIteration:
                break
