# 让测试能导入 src 布局下的 agent_framework 包（项目未做可编辑安装时的最小方案）
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
