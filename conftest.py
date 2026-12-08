"""确保从仓库根目录直接运行 pytest 时可导入 ``src/`` 下的项目包。

README 约定使用 ``PYTHONPATH=src``；此引导让未安装可编辑包的环境
（例如直接 ``pytest tests/``）同样能收集全部测试。
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
