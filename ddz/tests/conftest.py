"""把 ddz/ 加入 import 路径，保证从任意目录运行测试都能找到 env 包。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
