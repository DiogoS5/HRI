from pathlib import Path
import random

import pygame

from .config import ASSETS_DIR, BIN_HEIGHT, BIN_WIDTH, HAND_SIZE, TRASH_SIZE
from .models import ALL_TRASH_TYPES

# min(width,height) / max(width,height); below this, source is skipped when target is square.
_SQUARE_SOURCE_MIN_RATIO = 0.88


def _is_approximately_square(size: tuple[int, int], min_ratio: float) -> bool:
    w, h = size
    if w <= 0 or h <= 0:
        return False
    return min(w, h) / max(w, h) >= min_ratio


def _load_images_from_folder(folder: Path, target_size: tuple[int, int]) -> list[pygame.Surface]:
    if not folder.exists():
        return []
    want_square_sources = target_size[0] == target_size[1]
    loaded: list[pygame.Surface] = []
    for file in folder.iterdir():
        if file.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        try:
            img = pygame.image.load(str(file)).convert_alpha()
            if want_square_sources and not _is_approximately_square(
                img.get_size(), _SQUARE_SOURCE_MIN_RATIO
            ):
                continue
            loaded.append(pygame.transform.smoothscale(img, target_size))
        except pygame.error:
            continue
    return loaded


class AssetLibrary:
    def __init__(self) -> None:
        self.trash_images: dict[str, list[pygame.Surface]] = {
            trash_type: _load_images_from_folder(
                ASSETS_DIR / "trash" / trash_type, (TRASH_SIZE, TRASH_SIZE)
            )
            for trash_type in ALL_TRASH_TYPES
        }
        self.common_bin_images = _load_images_from_folder(
            ASSETS_DIR / "bin", (BIN_WIDTH, BIN_HEIGHT)
        )
        self.hand_open_images = _load_images_from_folder(
            ASSETS_DIR / "hands" / "open", HAND_SIZE
        )
        self.hand_grab_images = _load_images_from_folder(
            ASSETS_DIR / "hands" / "grab", HAND_SIZE
        )

    def get_random_trash_image(self, trash_type: str) -> pygame.Surface | None:
        images = self.trash_images.get(trash_type, [])
        return random.choice(images) if images else None

    def get_random_bin_image(self, trash_type: str) -> pygame.Surface | None:
        _ = trash_type
        images = self.common_bin_images
        return random.choice(images) if images else None

    def get_hand_image(self, closed: bool) -> pygame.Surface | None:
        images = self.hand_grab_images if closed else self.hand_open_images
        return random.choice(images) if images else None
