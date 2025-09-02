"""
日志管理与异常追踪工具，支持多进程安全日志、彩色/文件输出、异常自动捕获、函数/代码块耗时统计等。
"""
from __future__ import annotations

import logging
import functools
import traceback
import os
import time


debugger = logging.getLogger("debugger")

ALL_LEVELS = (logging.CRITICAL, logging.ERROR, logging.WARNING,
              logging.INFO, logging.DEBUG)


class FileFilter(logging.Filter):
    """
    日志过滤器，仅允许指定目录下的日志输出。
    """
    def __init__(self, dir_head):
        """
        :param dir_head: 需要过滤的目录路径
        """
        super().__init__()
        self.dir_head = os.path.abspath(dir_head)

    def filter(self, record: logging.LogRecord) -> bool:
        """
        判断日志记录是否属于指定目录。
        :param record: 日志记录对象
        :return: 是否允许输出
        """
        temp = os.path.commonprefix([record.pathname, self.dir_head])
        if os.path.exists(temp) and os.path.samefile(temp, self.dir_head):
            return True
        else:
            return False


def set_process_logger(name=None, stdout_level=logging.INFO,
                       file_path=None, file_level=logging.DEBUG,
                       starts_with=None, colored=True) -> logging.Logger:
    """
    初始化多进程安全的日志系统，支持彩色输出和文件输出。
    :param name: 日志器名称
    :param stdout_level: 控制台日志级别
    :param file_path: 日志文件路径
    :param file_level: 文件日志级别
    :param starts_with: 仅输出指定目录下的日志
    :param colored: 是否彩色输出
    :return: 日志器对象
    """
    if stdout_level not in ALL_LEVELS or file_level not in ALL_LEVELS:
        raise ValueError(" level is not allowed")

    logger = logging.getLogger(name=name)

    # logger level need to be debug level
    logger.setLevel(logging.DEBUG)
    # do not propagate information
    logger.propagate = False
    
    if colored:
        import termcolor
        fmt = termcolor.colored(
                "[pid: %(process)d, pname: %(processName)s], "\
                "[tid: %(thread)d, tname: %(threadName)s], "\
                "[%(asctime)s], [%(pathname)s-%(lineno)d], [%(levelname)s]: ",\
                color="blue") + "%(message)s"
    else:
        fmt =   "[pid: %(process)d, pname: %(processName)s], "\
                "[tid: %(thread)d, tname: %(threadName)s], "\
                "[%(asctime)s], [%(pathname)s-%(lineno)d], [%(levelname)s]: "\
                "%(message)s"
    
    formatter = logging.Formatter(fmt=fmt,
                                  datefmt="%a %b %d %H:%M:%S %Y")
    # stdout
    s_handler = logging.StreamHandler()
    s_handler.setLevel(stdout_level)
    s_handler.setFormatter(formatter)
    if starts_with is not None:
        s_handler.addFilter(FileFilter(starts_with))
    logger.addHandler(s_handler)

    if file_path is not None:
        if os.path.isfile(file_path):
            os.remove(file_path)
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        fmt = "[pid: %(process)d, pname: %(processName)s], "\
              "[tid: %(thread)d, tname: %(threadName)s], "\
              "[%(asctime)s], [%(pathname)s-%(lineno)d], [%(levelname)s]: "\
               "%(message)s"
        f_formatter = logging.Formatter(fmt=fmt,
                                        datefmt="%a %b %d %H:%M:%S %Y")
        # file
        f_handler = logging.FileHandler(file_path)
        f_handler.setLevel(file_level)
        f_handler.setFormatter(f_formatter)
        if starts_with is not None:
            f_handler.addFilter(FileFilter(starts_with))
        logger.addHandler(f_handler)
    return logger


def remove_dir_recursively(dirname) -> None:
    """
    递归删除指定目录及其所有文件。
    :param dirname: 目标目录
    """
    if os.path.isdir(dirname):
        for root, _, files in os.walk(dirname):
            for file in files:
                os.remove(os.path.join(root, file))
        os.rmdir(dirname)


def wrap_traceback(func):
    """
    装饰器：自动捕获异常并记录traceback到日志。
    :param func: 被装饰的函数
    :return: 包装后的函数
    """
    @functools.wraps(func)
    def wrapped_func(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception:
            debugger.error(traceback.format_exc())
            raise

    return wrapped_func


class _WrapLoggingTime:
    """
    装饰器类：统计函数执行耗时并输出日志。
    """
    def __init__(self, level=logging.DEBUG):
        """
        :param level: 日志级别
        """
        assert level in ALL_LEVELS
        self.level = level
    
    def __call__(self, func):
        """
        :param func: 被装饰的函数
        :return: 包装后的函数
        """
        @functools.wraps(func)
        def wrapped_func(*args, **kwargs):
            beg = time.perf_counter()
            ret = func(*args, **kwargs)
            end = time.perf_counter()
            msg = f"func {func.__name__} in module {func.__module__}, execute time is: {end - beg}s."
            if self.level == logging.DEBUG:
                debugger.debug(msg)
            else:
                debugger.info(msg)
            return ret
        return wrapped_func


def wrap_logging_time(level=logging.DEBUG):
    """
    装饰器：统计函数执行耗时。
    :param level: 日志级别或被装饰函数
    :return: 包装后的函数或装饰器
    """
    if callable(level):
        return _WrapLoggingTime()(level)
    return _WrapLoggingTime(level)


class LoggingTimeContext:
    """
    上下文管理器：统计代码块执行耗时并输出日志。
    """
    def __init__(self, level=logging.DEBUG,  msg_prefix: str = '', enabled: bool = True):
        """
        :param level: 日志级别
        :param msg_prefix: 日志前缀
        :param enabled: 是否启用统计
        """
        self.level = level
        self.msg_prefix = msg_prefix
        self.enabled = enabled

    def __enter__(self):
        """
        进入上下文，记录起始时间。
        :return: self
        """
        if self.enabled:
            self.beg = time.perf_counter()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """
        退出上下文，输出耗时日志。
        :param exc_type: 异常类型
        :param exc_val: 异常值
        :param exc_tb: 异常traceback
        :return: False（不抑制异常）
        """
        if self.enabled:
            self.end = time.perf_counter()
            msg = f"{self.msg_prefix} execute time is: {self.end - self.beg}s."
            if self.level == logging.DEBUG:
                debugger.debug(msg)
            else:
                debugger.info(msg)
        return False
