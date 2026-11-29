"""Track-centric radar algorithm components.

Implements cascade vehicle-to-track matching, batched armor recognition,
temporal identity confirmation, and slot-based target assignment.
"""

from .pipeline import TrackedRadarPipeline
from .types import AlgorithmFrameResult, TargetOutput, TargetState

__all__ = [
    "AlgorithmFrameResult",
    "TargetOutput",
    "TargetState",
    "TrackedRadarPipeline",
]
