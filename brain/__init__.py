"""与具体视觉语言模型和仿真器无关的导航任务接口。"""

from .agent import NavigationAgent, UnsupportedInstruction

__all__ = ["NavigationAgent", "UnsupportedInstruction"]
