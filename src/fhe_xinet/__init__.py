"""Model definitions only. Training lives in fhe_distill; conversion in fhe_tools."""
from .teacher import XiNet
from .student import FHEStyleNet, make_model
from .legacy_student import StudentXiNet

__all__ = ["XiNet", "FHEStyleNet", "StudentXiNet", "make_model"]
