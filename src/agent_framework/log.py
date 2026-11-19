"""统一日志出口。

用法（业务代码只依赖这一个入口）：
    from agent_framework.log import logger

    logger.debug("细节信息")
    logger.info("正常流程")
    logger.warning("可疑但可继续")
    logger.exception("捕获到异常时自动附堆栈")

设计说明：
- 底层实现是 loguru，但业务代码不要直接 import loguru，
  统一从本模块取 logger —— 以后换实现只改这一个文件。
- 导入即自动配置（幂等）：控制台彩色输出 + 文件日志（logs/ 按天滚动，保留 7 天）。
- 需要调整级别 / 关闭某一侧输出时，调用 configure_logging(level=..., console=..., file=...)，
  必须在首次导入前或接受"仅首次配置生效"的语义。
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from loguru import logger

__all__ = ["logger", "configure_logging", "LOG_DIR"]

# 项目根目录（src/agent_framework/log.py 往上三级 = 项目根）
LOG_DIR = Path(__file__).resolve().parents[2] / "logs"

DEFAULT_LEVEL = "INFO"

_CONSOLE_FORMAT = (
    "<green>{time:HH:mm:ss.SSS}</green> | <level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
)
_FILE_FORMAT = (
    "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | "
    "{name}:{function}:{line} - {message}"
)

_configured = False


def configure_logging(
    level: str = DEFAULT_LEVEL,
    *,
    console: bool = True,
    file: bool = True,
    log_dir: Path | None = None,
) -> Any:
    """配置日志输出，幂等：只有第一次调用生效。

    参数：
        level:   最低输出级别（DEBUG/INFO/WARNING/ERROR）
        console: 是否输出到控制台（stderr，彩色，非 TTY 时自动无色）
        file:    是否写文件（logs/app_YYYYMMDD.log，按天滚动，保留 7 天）
        log_dir: 文件日志目录，默认项目根/logs
    返回：
        配置好的 logger 实例
    """
    global _configured
    if _configured:
        return logger
    _configured = True

    logger.remove()  # 移除 loguru 内置默认 handler，保证格式统一可控

    if console:
        logger.add(
            sys.stderr,
            level=level,
            format=_CONSOLE_FORMAT,
            # 终端不支持 ANSI 时自动关闭彩色（如被 pytest 捕获、重定向到文件）
            colorize=sys.stderr.isatty(),
        )

    if file:
        target_dir = Path(log_dir) if log_dir is not None else LOG_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        logger.add(
            target_dir / "app_{time:YYYYMMDD}.log",
            level=level,
            format=_FILE_FORMAT,
            encoding="utf-8",
            rotation="00:00",     # 每天零点切分
            retention="7 days",   # 只保留最近 7 天
            enqueue=False,        # 单线程场景不需要异步队列
        )

    return logger


# 导入即配置（幂等），业务代码直接 `from agent_framework.log import logger` 即可用
configure_logging()