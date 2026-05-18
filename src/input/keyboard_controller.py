import pygame

from ..config import HAND_SPEED, WINDOW_HEIGHT, WINDOW_WIDTH
from ..models import HandState


class KeyboardHandController:
    def __init__(self, start_x: float, start_y: float) -> None:
        self.x = start_x
        self.y = start_y
        self._space_down = False
        self._grab_edge = False
        self._release_edge = False
        self._is_closed = False

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE and not self._space_down:
            self._space_down = True
            if self._is_closed:
                self._release_edge = True
            else:
                self._grab_edge = True
            self._is_closed = not self._is_closed
        elif event.type == pygame.KEYUP and event.key == pygame.K_SPACE:
            self._space_down = False

    def update(self, dt_s: float) -> None:
        keys = pygame.key.get_pressed()
        dx = 0.0
        dy = 0.0
        if keys[pygame.K_LEFT]:
            dx -= HAND_SPEED * dt_s
        if keys[pygame.K_RIGHT]:
            dx += HAND_SPEED * dt_s
        if keys[pygame.K_UP]:
            dy -= HAND_SPEED * dt_s
        if keys[pygame.K_DOWN]:
            dy += HAND_SPEED * dt_s

        self.x = max(0, min(WINDOW_WIDTH, self.x + dx))
        self.y = max(0, min(WINDOW_HEIGHT, self.y + dy))

    def get_state(self) -> HandState:
        state = HandState(
            x=self.x,
            y=self.y,
            grab_pressed=self._grab_edge,
            release_pressed=self._release_edge,
            raw_grab_closed=self._is_closed,
        )
        self._grab_edge = False
        self._release_edge = False
        return state

