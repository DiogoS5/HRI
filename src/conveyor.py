import random
from typing import Callable

import pygame

from .config import (
    CONVEYOR_HEIGHT,
    CONVEYOR_WIDTH,
    CONVEYOR_X,
    CONVEYOR_Y,
    TRASH_SPEED_PX_S,
    TRASH_SIZE,
    WINDOW_HEIGHT,
)
from .models import ALL_TRASH_TYPES, TrashItem


class ConveyorManager:
    def __init__(self, sprite_provider: Callable[[str], pygame.Surface | None]) -> None:
        self._sprite_provider = sprite_provider
        self.items: list[TrashItem] = []
        self._item_counter = 0
        self._next_spawn_s = 0.0

    def update(self, dt_s: float) -> None:
        for item in self.items:
            if not item.is_grabbed:
                item.rect.y += int(item.speed_px_s * dt_s)

    def spawn_if_due(self, now_s: float, spawn_interval_s: float) -> TrashItem | None:
        if now_s < self._next_spawn_s:
            return None
        item = self.spawn_item(now_s)
        self._next_spawn_s = now_s + max(0.05, spawn_interval_s)
        return item

    def reset_spawn_clock(self, now_s: float) -> None:
        self._next_spawn_s = now_s + 0.45

    def spawn_item(self, now_s: float, forced_type: str | None = None) -> TrashItem:
        self._item_counter += 1
        trash_type = forced_type if forced_type is not None else random.choice(ALL_TRASH_TYPES)
        speed = TRASH_SPEED_PX_S
        x = CONVEYOR_X + (CONVEYOR_WIDTH - TRASH_SIZE) // 2
        y = -TRASH_SIZE
        rect = pygame.Rect(x, y, TRASH_SIZE, TRASH_SIZE)
        item = TrashItem(
            item_id=self._item_counter,
            trash_type=trash_type,
            rect=rect,
            speed_px_s=speed,
            spawned_at_s=now_s,
            sprite=self._sprite_provider(trash_type),
        )
        self.items.append(item)
        return item

    def remove_out_of_bounds(self) -> list[TrashItem]:
        missed = [item for item in self.items if item.rect.top > WINDOW_HEIGHT + TRASH_SIZE]
        self.items = [item for item in self.items if item not in missed]
        return missed

    def remove_by_id(self, item_id: int) -> None:
        self.items = [i for i in self.items if i.item_id != item_id]

    def clear(self) -> None:
        self.items = []

