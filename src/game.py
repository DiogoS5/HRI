from __future__ import annotations

import math
import random
from typing import Optional

import pygame

from .assets_loader import AssetLibrary
from .config import (
    BACKGROUND_COLOR,
    BIN_GAP,
    BIN_HEIGHT,
    BIN_WIDTH,
    CONVEYOR_COLOR,
    CONVEYOR_HEIGHT,
    CONVEYOR_WIDTH,
    CONVEYOR_X,
    CONVEYOR_Y,
    FPS,
    HAND_PICKUP_RADIUS,
    TEST_INTERVAL_END_S,
    TEST_INTERVAL_START_S,
    TEST_ITEMS,
    TEXT_COLOR,
    TRAINING_INTERVAL_END_S,
    TRAINING_INTERVAL_START_S,
    TRAINING_ITEMS,
    TRASH_SIZE,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
)
from .conveyor import ConveyorManager
from .input.gesture_controller import GestureHandController
from .input.keyboard_controller import KeyboardHandController
from .logging.session_logger import SessionLogger
from .ml.trash_classifier import TrashClassifier
from .models import (
    ALL_TRASH_TYPES,
    BinArea,
    HandState,
    ItemMetricsRecord,
    SessionMetrics,
    TrashItem,
)


class SortingGame:
    def __init__(self) -> None:
        pygame.init()
        pygame.display.set_caption("Recycling Game")
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("arial", 24)
        self.small_font = pygame.font.SysFont("arial", 18)

        self.assets = AssetLibrary()
        self.running = True
        self.mode: Optional[str] = None
        self.controller: Optional[KeyboardHandController | GestureHandController] = None
        self.logger: Optional[SessionLogger] = None
        self.metrics: Optional[SessionMetrics] = None
        self.start_time_s = 0.0
        self.round_name = ""
        self.round_target_spawns = 0
        self.round_spawned = 0
        self.round_completed = False

        self.conveyor = ConveyorManager(self.assets.get_random_trash_image)
        self.bins: list[BinArea] = []
        self.carried_item: Optional[TrashItem] = None
        self.last_hand_state = HandState(x=WINDOW_WIDTH / 2, y=WINDOW_HEIGHT / 2)
        self.wrong_drop_markers: list[tuple[float, float, float]] = []
        self.status_message = (
            "Choose mode: [1] Keyboard  [2] Gesture  [3] Keyboard+AI  [4] Gesture+AI"
        )
        self.ai_assist = False
        self._trash_classifier: Optional[TrashClassifier] = None
        self._ai_classifier_cache: Optional[TrashClassifier] = None
        self._ai_predicted_type: Optional[str] = None
        self._ai_confidence: float = 0.0
        self._item_records: dict[int, ItemMetricsRecord] = {}

    def _build_bins(self) -> list[BinArea]:
        categories = ALL_TRASH_TYPES[:]
        random.shuffle(categories)
        left_x = BIN_GAP + 14
        right_x = WINDOW_WIDTH - BIN_WIDTH - BIN_GAP - 14
        top_start = 48
        step_y = BIN_HEIGHT + 42
        bins: list[BinArea] = []
        for i, trash_type in enumerate(categories[:4]):
            rect = pygame.Rect(left_x, top_start + i * step_y, BIN_WIDTH, BIN_HEIGHT)
            bins.append(
                BinArea(
                    trash_type=trash_type,
                    rect=rect,
                    sprite=self.assets.get_random_bin_image(trash_type),
                )
            )
        for i, trash_type in enumerate(categories[4:]):
            rect = pygame.Rect(right_x, top_start + i * step_y, BIN_WIDTH, BIN_HEIGHT)
            bins.append(
                BinArea(
                    trash_type=trash_type,
                    rect=rect,
                    sprite=self.assets.get_random_bin_image(trash_type),
                )
            )
        return bins

    def _start_round(self, round_name: str) -> None:
        self.round_name = round_name
        self.round_target_spawns = TRAINING_ITEMS if round_name == "training" else TEST_ITEMS
        self.round_spawned = 0
        self.round_completed = False
        self.carried_item = None
        self.wrong_drop_markers = []
        self.conveyor.clear()
        self.bins = self._build_bins()
        now_s = pygame.time.get_ticks() / 1000.0
        self.conveyor.reset_spawn_clock(now_s)
        self._clear_ai_hint()

    def _track_spawn(self, item: TrashItem) -> None:
        self._item_records[item.item_id] = ItemMetricsRecord(
            item_id=item.item_id,
            trash_type=item.trash_type,
            round_name=self.round_name,
        )

    def _track_grab(self, item: TrashItem, now_s: float) -> None:
        record = self._item_records.get(item.item_id)
        if record is None:
            return
        record.grabbed = True
        item.grabbed_at_s = now_s

    def _set_grab_duration(self, item: TrashItem) -> None:
        record = self._item_records.get(item.item_id)
        if record is None or item.grabbed_at_s is None or item.released_at_s is None:
            return
        record.grab_duration_s = item.released_at_s - item.grabbed_at_s

    def _finalize_item(self, item_id: int) -> None:
        record = self._item_records.pop(item_id, None)
        if record is None or not self.logger or not self.metrics:
            return
        self.metrics.items.append(record)
        self.logger.log_item(record)

    def run(self) -> None:
        while self.running:
            dt_s = self.clock.tick(FPS) / 1000.0
            self._handle_events()
            if self.mode:
                self._update_game(dt_s)
            self._render()
        self._cleanup()

    def _start_mode(self, mode: str, *, classifier: Optional[TrashClassifier] = None) -> None:
        self.mode = mode
        self.ai_assist = mode in ("keyboard_ai", "gesture_ai")
        self._trash_classifier = classifier if self.ai_assist else None
        self.logger = SessionLogger(mode, ai_assist=self.ai_assist)
        self.metrics = SessionMetrics(
            mode=mode,
            started_at_s=pygame.time.get_ticks() / 1000.0,
            ai_assist=self.ai_assist,
        )
        self.start_time_s = self.metrics.started_at_s
        self._item_records = {}
        self.conveyor = ConveyorManager(self.assets.get_random_trash_image)
        self.bins = self._build_bins()

        sx = WINDOW_WIDTH // 2
        sy = WINDOW_HEIGHT // 2
        if mode in ("keyboard", "keyboard_ai"):
            self.controller = KeyboardHandController(sx, sy)
        else:
            self.controller = GestureHandController(sx, sy)

        self._start_round("training")
        label = mode.replace("_", " ").upper()
        self.status_message = f"Mode: {label} | TRAINING ROUND"

    def _end_mode(self) -> None:
        if not self.mode or not self.metrics or not self.logger:
            return
        now_s = pygame.time.get_ticks() / 1000.0
        elapsed_s = max(0.001, now_s - self.start_time_s)
        for item_id in list(self._item_records):
            record = self._item_records[item_id]
            if record.dropped_correctly is None:
                record.dropped_correctly = False
            self._finalize_item(item_id)
        self.logger.write_session_footer(self.metrics, elapsed_s)
        self.status_message = (
            f"Session ended ({self.mode}). Saved logs as {self.logger.session_id}. "
            "Press [1]-[4] for a new session."
        )
        if isinstance(self.controller, GestureHandController):
            self.controller.stop()
        self._trash_classifier = None
        self.ai_assist = False
        self._clear_ai_hint()
        self._item_records = {}
        self.mode = None
        self.controller = None
        self.logger = None
        self.metrics = None

    def _handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                if self.mode:
                    self._end_mode()
                else:
                    self.running = False
                return

            if not self.mode and event.type == pygame.KEYDOWN:
                if event.key == pygame.K_1:
                    self._start_mode("keyboard")
                elif event.key == pygame.K_2:
                    self._start_mode("gesture")
                elif event.key == pygame.K_3:
                    self._start_ai_mode("keyboard_ai")
                elif event.key == pygame.K_4:
                    self._start_ai_mode("gesture_ai")
                continue

            if self.controller:
                self.controller.handle_event(event)

    def _render_menu(self) -> None:
        self.screen.fill(BACKGROUND_COLOR)
        self._draw_hud()
        pygame.display.flip()

    def _pump_menu_events(self) -> bool:
        """Process events while on menu. Returns False if the app should quit."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                self.running = False
                return False
        return True

    def _ensure_ai_classifier(self) -> Optional[TrashClassifier]:
        if self._ai_classifier_cache is not None and self._ai_classifier_cache.available:
            return self._ai_classifier_cache

        clf = TrashClassifier()
        quit_during_load = False

        def on_status(msg: str) -> None:
            nonlocal quit_during_load
            self.status_message = f"Loading AI: {msg}"
            self._render_menu()
            if not self._pump_menu_events():
                quit_during_load = True

        try:
            clf.load(on_status)
        except Exception as e:  # noqa: BLE001
            self.status_message = f"AI load failed: {e}"
            self._render_menu()
            return None

        if quit_during_load or not self.running:
            return None

        self._ai_classifier_cache = clf
        return clf

    def _start_ai_mode(self, mode: str) -> None:
        classifier = self._ensure_ai_classifier()
        if classifier is None or not self.running:
            return
        self._start_mode(mode, classifier=classifier)

    def _update_game(self, dt_s: float) -> None:
        if not self.mode or not self.controller or not self.logger or not self.metrics:
            return
        now_s = pygame.time.get_ticks() / 1000.0

        self.controller.update(dt_s)
        hand = self.controller.get_state()
        self.last_hand_state = hand
        self.wrong_drop_markers = [m for m in self.wrong_drop_markers if m[2] > now_s]

        self.conveyor.update(dt_s)
        interval_s = self._current_spawn_interval()
        spawned = None
        if self.round_spawned < self.round_target_spawns:
            spawned = self.conveyor.spawn_if_due(now_s, interval_s)
        if spawned is not None:
            self.round_spawned += 1
            self._track_spawn(spawned)

        if hand.grab_pressed and self.carried_item is None:
            nearest = self._nearest_item(hand.x, hand.y)
            if nearest is not None:
                nearest.is_grabbed = True
                self._track_grab(nearest, now_s)
                self.carried_item = nearest
                if self.ai_assist:
                    self._handle_ai_grab_prediction(nearest)

        if self.carried_item is not None:
            self.carried_item.rect.center = (int(hand.x), int(hand.y))
            if hand.release_pressed:
                self._clear_ai_hint()
                self.carried_item.is_grabbed = False
                self.carried_item.released_at_s = now_s
                self._set_grab_duration(self.carried_item)
                self._check_sort(self.carried_item, now_s)
                self.carried_item = None

        missed_items = self.conveyor.remove_out_of_bounds()
        for missed in missed_items:
            if missed is self.carried_item:
                continue
            record = self._item_records.get(missed.item_id)
            if record is not None and record.dropped_correctly is None:
                record.dropped_correctly = False
            self._finalize_item(missed.item_id)

        self._update_round_progress(now_s)

    def _current_spawn_interval(self) -> float:
        if self.round_target_spawns <= 1:
            return TRAINING_INTERVAL_START_S
        progress = min(1.0, self.round_spawned / self.round_target_spawns)
        if self.round_name == "training":
            start = TRAINING_INTERVAL_START_S
            end = TRAINING_INTERVAL_END_S
        else:
            start = TEST_INTERVAL_START_S
            end = TEST_INTERVAL_END_S
        return start + (end - start) * progress

    def _update_round_progress(self, now_s: float) -> None:
        if self.round_completed:
            return
        all_spawned = self.round_spawned >= self.round_target_spawns
        no_items_left = len(self.conveyor.items) == 0 and self.carried_item is None
        if not (all_spawned and no_items_left):
            return

        self.round_completed = True

        if self.round_name == "training":
            self._start_round("test")
            label = (self.mode or "").replace("_", " ").upper()
            self.status_message = (
                f"Mode: {label} | TEST ROUND ({TEST_ITEMS} items) | Bin order randomized"
            )
        else:
            self._end_mode()

    def _nearest_item(self, x: float, y: float) -> Optional[TrashItem]:
        candidates = [item for item in self.conveyor.items if not item.is_grabbed]
        if not candidates:
            return None
        best: Optional[TrashItem] = None
        best_dist = 1e9
        for item in candidates:
            dist = math.hypot(item.rect.centerx - x, item.rect.centery - y)
            if dist < best_dist:
                best_dist = dist
                best = item
        if best is not None and best_dist <= HAND_PICKUP_RADIUS:
            return best
        return None

    def _clear_ai_hint(self) -> None:
        self._ai_predicted_type = None
        self._ai_confidence = 0.0

    def _preview_surface_for_item(self, item: TrashItem) -> pygame.Surface:
        surf = pygame.Surface((TRASH_SIZE, TRASH_SIZE), pygame.SRCALPHA)
        surf.fill((0, 0, 0, 0))
        rect = pygame.Rect(0, 0, TRASH_SIZE, TRASH_SIZE)
        pygame.draw.rect(surf, (180, 150, 85), rect, border_radius=8)
        text = self.small_font.render(item.trash_type[:3].upper(), True, (15, 15, 15))
        surf.blit(text, (8, 18))
        return surf

    def _handle_ai_grab_prediction(self, item: TrashItem) -> None:
        if self._trash_classifier is None:
            return
        self._clear_ai_hint()
        surf = item.sprite if item.sprite is not None else self._preview_surface_for_item(item)
        predicted, confidence = self._trash_classifier.predict(surf)
        record = self._item_records.get(item.item_id)
        if record is not None:
            record.ai_confidence = confidence
            record.ai_correct = predicted == item.trash_type
        self._ai_predicted_type = predicted
        self._ai_confidence = confidence

    def _ai_should_highlight_bin(self, bin_area: BinArea) -> bool:
        if (
            not self.ai_assist
            or self.carried_item is None
            or self._ai_predicted_type is None
        ):
            return False
        return bin_area.trash_type == self._ai_predicted_type

    def _check_sort(self, item: TrashItem, now_s: float) -> None:
        collided_bin = None
        for bin_area in self.bins:
            if bin_area.rect.colliderect(item.rect):
                collided_bin = bin_area
                break
        if collided_bin is None:
            return

        item.sorted_at_s = now_s
        record = self._item_records.get(item.item_id)
        if record is not None:
            record.dropped_correctly = collided_bin.trash_type == item.trash_type

        if collided_bin.trash_type != item.trash_type:
            self.wrong_drop_markers.append((item.rect.centerx, item.rect.centery, now_s + 0.7))

        self.conveyor.remove_by_id(item.item_id)
        self._finalize_item(item.item_id)

    def _draw_item(self, item: TrashItem) -> None:
        if item.sprite is not None:
            self.screen.blit(item.sprite, item.rect.topleft)
        else:
            pygame.draw.rect(self.screen, (180, 150, 85), item.rect, border_radius=8)
            text = self.small_font.render(item.trash_type[:3].upper(), True, (15, 15, 15))
            self.screen.blit(text, (item.rect.x + 8, item.rect.y + 18))

    def _draw_bin(self, bin_area: BinArea, highlight: bool) -> None:
        if bin_area.sprite is not None:
            self.screen.blit(bin_area.sprite, bin_area.rect.topleft)
            label_y = bin_area.rect.bottom + 4
        else:
            pygame.draw.rect(self.screen, (80, 80, 100), bin_area.rect, border_radius=12)
            label_y = bin_area.rect.bottom + 4
        if highlight:
            glow = pygame.Surface(
                (bin_area.rect.width, bin_area.rect.height),
                pygame.SRCALPHA,
            )
            glow.fill((60, 200, 120, 72))
            self.screen.blit(glow, bin_area.rect.topleft)
            pygame.draw.rect(
                self.screen,
                (20, 160, 80),
                bin_area.rect,
                width=5,
                border_radius=12,
            )
        label = self.small_font.render(bin_area.trash_type.upper(), True, TEXT_COLOR)
        label_x = bin_area.rect.centerx - label.get_width() // 2
        self.screen.blit(label, (label_x, label_y))

    def _render(self) -> None:
        self.screen.fill(BACKGROUND_COLOR)

        pygame.draw.rect(
            self.screen,
            CONVEYOR_COLOR,
            pygame.Rect(CONVEYOR_X, CONVEYOR_Y, CONVEYOR_WIDTH, CONVEYOR_HEIGHT),
            border_radius=14,
        )

        for bin_area in self.bins:
            self._draw_bin(bin_area, self._ai_should_highlight_bin(bin_area))
        for item in self.conveyor.items:
            self._draw_item(item)
        self._draw_wrong_drop_markers()

        if self.controller:
            hand = self.last_hand_state
            hand_img = self.assets.get_hand_image(hand.raw_grab_closed)
            if hand_img is not None:
                rect = hand_img.get_rect(center=(int(hand.x), int(hand.y)))
                self.screen.blit(hand_img, rect.topleft)
            else:
                pygame.draw.circle(
                    self.screen,
                    (220, 90, 90) if hand.raw_grab_closed else (90, 220, 160),
                    (int(hand.x), int(hand.y)),
                    26,
                )

        self._draw_hud()
        pygame.display.flip()

    def _draw_wrong_drop_markers(self) -> None:
        for x, y, _expires_at in self.wrong_drop_markers:
            size = 22
            thickness = 5
            color = (230, 60, 60)
            pygame.draw.line(
                self.screen,
                color,
                (int(x - size), int(y - size)),
                (int(x + size), int(y + size)),
                thickness,
            )
            pygame.draw.line(
                self.screen,
                color,
                (int(x - size), int(y + size)),
                (int(x + size), int(y - size)),
                thickness,
            )

    def _draw_hud(self) -> None:
        status = self.font.render(self.status_message, True, TEXT_COLOR)
        self.screen.blit(status, (20, 18))
        y = 46
        if isinstance(self.controller, GestureHandController):
            if not self.controller.is_available():
                err = self.controller.error_message() or "Gesture control unavailable"
                line = self.small_font.render(f"Gesture: {err}", True, (180, 40, 40))
                self.screen.blit(line, (20, y))
                y += 24
            elif not self.controller.hand_seen():
                line = self.small_font.render(
                    "Gesture: show your hand to the webcam", True, TEXT_COLOR
                )
                self.screen.blit(line, (20, y))
                y += 24
        if (
            self.ai_assist
            and self.mode
            and self.carried_item is not None
            and self._ai_predicted_type is not None
        ):
            line = (
                f"AI hint: {self._ai_predicted_type.upper()} "
                f"({self._ai_confidence * 100:.0f}%)"
            )
            hint = self.small_font.render(line, True, TEXT_COLOR)
            self.screen.blit(hint, (20, y))

    def _cleanup(self) -> None:
        if isinstance(self.controller, GestureHandController):
            self.controller.stop()
        pygame.quit()

