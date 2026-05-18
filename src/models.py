from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import pygame


class TrashType(str, Enum):
    PLASTIC = "plastic"
    METAL = "metal"
    GLASS = "glass"
    BIOLOGICAL = "biological"
    BATTERY = "battery"
    PAPER = "paper"
    CARDBOARD = "cardboard"
    CLOTHES = "clothes"


ALL_TRASH_TYPES = [t.value for t in TrashType]


@dataclass
class TrashItem:
    item_id: int
    trash_type: str
    rect: pygame.Rect
    speed_px_s: float
    spawned_at_s: float
    grabbed_at_s: Optional[float] = None
    released_at_s: Optional[float] = None
    sorted_at_s: Optional[float] = None
    is_grabbed: bool = False
    sprite: Optional[pygame.Surface] = None


@dataclass
class BinArea:
    trash_type: str
    rect: pygame.Rect
    sprite: Optional[pygame.Surface] = None


@dataclass
class HandState:
    x: float
    y: float
    grab_pressed: bool = False
    release_pressed: bool = False
    raw_grab_closed: bool = False


@dataclass
class ItemMetricsRecord:
    item_id: int
    trash_type: str
    round_name: str = ""
    grabbed: bool = False
    grab_duration_s: Optional[float] = None
    dropped_correctly: Optional[bool] = None
    ai_correct: Optional[bool] = None
    ai_confidence: Optional[float] = None


@dataclass
class SessionMetrics:
    mode: str
    started_at_s: float
    ai_assist: bool = False
    items: list[ItemMetricsRecord] = field(default_factory=list)
