"""
Hand "closed / grab" detection for MediaPipe Hand Landmarker landmarks.
"""

from __future__ import annotations

from typing import Protocol, Sequence


class _LM(Protocol):
    x: float | None
    y: float | None


# Thumb tip (4) to index tip (8), divided by hand size; small => pinch grab.
PINCH_RATIO_CLOSED = 0.42

# How many of the four fingers (index..pinky) must be folded to count as a fist.
_MIN_FOLDED_FINGERS = 3


def _dist(a: _LM, b: _LM) -> float:
    ax, ay = a.x or 0.0, a.y or 0.0
    bx, by = b.x or 0.0, b.y or 0.0
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


# Wrist + finger bases (MCPs): stable palm anchor; fingertips excluded on purpose.
_PALM_LANDMARK_IDX = (0, 5, 9, 13, 17)


def palm_center_norm(lm: Sequence[_LM]) -> tuple[float, float]:
    """
    Normalized (x, y) for cursor / control. Mean of wrist and the four MCP joints
    so opening the hand does not yank the point toward extended fingertips.
    """
    if len(lm) < 21:
        return 0.5, 0.5
    n = len(_PALM_LANDMARK_IDX)
    sx = sum((lm[i].x or 0.0) for i in _PALM_LANDMARK_IDX) / n
    sy = sum((lm[i].y or 0.0) for i in _PALM_LANDMARK_IDX) / n
    return sx, sy


def hand_scale(lm: Sequence[_LM]) -> float:
    """Hand size proxy: middle fingertip (12) to wrist (0)."""
    return max(0.03, _dist(lm[12], lm[0]))


def is_pinch_closure(lm: Sequence[_LM], scale: float | None = None) -> bool:
    if len(lm) < 21:
        return False
    s = hand_scale(lm) if scale is None else max(0.03, scale)
    return (_dist(lm[4], lm[8]) / s) < PINCH_RATIO_CLOSED


def _finger_folded_tip_vs_pip(lm: Sequence[_LM], pip_idx: int, tip_idx: int) -> bool:
    """
    Folded: fingertip has moved toward the palm — closer to wrist than the PIP is.
    Open: tip is farther from wrist than PIP (finger extended).
    """
    wrist = lm[0]
    return _dist(lm[tip_idx], wrist) < _dist(lm[pip_idx], wrist)


def _folded_finger_count(lm: Sequence[_LM]) -> int:
    # PIP and tip indices per finger (index, middle, ring, pinky).
    pairs = ((6, 8), (10, 12), (14, 16), (18, 20))
    return sum(1 for pip_i, tip_i in pairs if _finger_folded_tip_vs_pip(lm, pip_i, tip_i))


def is_hand_closed(lm: Sequence[_LM]) -> bool:
    if len(lm) < 21:
        return False
    scale = hand_scale(lm)
    if is_pinch_closure(lm, scale):
        return True
    return _folded_finger_count(lm) >= _MIN_FOLDED_FINGERS
