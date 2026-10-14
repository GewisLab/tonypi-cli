import sys

import typer

from .cli.commands import app

__version__ = "0.2.0"
__author__ = "Gewis Lab"
__tagline__ = "For TonyPi"

# 中文 Windows 的 ANSI 代码页 cp936(GBK) 不含这些符号;
# 一旦 stdout/stderr 被重定向或管道 (tonypi ... > log | more, IDE 外部工具, CI),
# rich/print 写它们就会 UnicodeEncodeError, 而且崩在文件已写入之后, 用户看到失败但产物已生成。
_CRITICAL_SYMBOLS = "✓✗⚠"


def _harden_stdio():
    """遗留编码下把标准流切成 utf-8 + errors='replace', 保证永不因符号崩溃。

    Windows 原生控制台从 Python 3.6 起 (PEP 528) 本身就是 utf-8, 探测直接通过;
    只有重定向/管道回落到 locale 编码 (cp936) 时才会真的 reconfigure。
    """
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is None:
            continue
        enc = (getattr(stream, "encoding", None) or "").lower().replace("-", "").replace("_", "")
        if not enc or enc.startswith("utf"):
            continue
        try:
            _CRITICAL_SYMBOLS.encode(enc)
            continue                                  # 该编码能表示, 不动
        except (UnicodeEncodeError, LookupError):
            pass
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            # 非 TextIOWrapper (pytest 捕获/已替换对象) 时放弃, 不阻断启动
            pass


def main():
    _harden_stdio()
    app()


if __name__ == "__main__":
    main()
