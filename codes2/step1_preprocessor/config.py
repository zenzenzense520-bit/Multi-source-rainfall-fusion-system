# step1_preprocessor/config.py — 转发至 codes2/config.py（唯一真相源）
import os, sys
_parent = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _parent not in sys.path:
    sys.path.insert(0, _parent)
from codes2.config import *
