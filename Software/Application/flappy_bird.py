"""Flappy Bird for BCI testing. Jumps on Space/Up or a "JUMP" datagram on UDP 127.0.0.1:5005."""

import argparse
import math
import os
import random
import socket
import sys
import time
from typing import List, Optional, Tuple

import pygame

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import FLAPPY_UDP_HOST, FLAPPY_UDP_PORT  # noqa: E402

WIDTH, HEIGHT = 480, 640
GROUND_Y = 570
FPS = 60

BIRD_X = 110
BIRD_R = 17
GRAVITY = 0.44
JUMP_VELOCITY = -8.2
MAX_FALL_SPEED = 10.5

PIPE_WIDTH = 66
PIPE_GAP = 175  # wider than the original game; blink-to-jump latency is ~100 ms
PIPE_SPEED = 3.0
PIPE_SPAWN_FRAMES = 95
CRASH_GRACE_SEC = 0.60


def _port_number(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid port integer: {raw!r}") from exc
    if not (1 <= val <= 65535):
        raise argparse.ArgumentTypeError(f"port must be in 1..65535, got {val}")
    return val


def _non_negative_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer: {raw!r}") from exc
    if val < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {val}")
    return val


class FlappyBCIGame:
    def __init__(
        self,
        udp_host: str = FLAPPY_UDP_HOST,
        udp_port: int = FLAPPY_UDP_PORT,
        crash_grace_sec: float = CRASH_GRACE_SEC,
    ) -> None:
        port = int(udp_port)
        if not (1 <= port <= 65535):
            raise ValueError(f"udp_port must be in 1..65535, got {udp_port}")
        self.udp_host = udp_host
        self.udp_port = port
        self.crash_grace_sec = max(0.0, float(crash_grace_sec))
        self._sock: Optional[socket.socket] = None
        self.udp_error: str = ""
        self.best_score = 0
        self.udp_jumps = 0
        self.last_udp_time = -math.inf
        self.last_udp_label = "waiting"
        self.crash_mono = 0.0
        self.reset_round()

    def reset_round(self) -> None:
        self.bird_y = HEIGHT / 2 - 30
        self.bird_vy = 0.0
        self.pipes: List[Tuple[float, int, bool]] = []  # (x, gap centre, scored)
        self.score = 0
        self.game_over = False
        self.crash_mono = 0.0
        self.frame = 0

    @staticmethod
    def pipe_rects(x: float, gap_y: int) -> Tuple[pygame.Rect, pygame.Rect]:
        top_h = gap_y - PIPE_GAP // 2
        bottom_y = gap_y + PIPE_GAP // 2
        top = pygame.Rect(int(x), 0, PIPE_WIDTH, top_h)
        bottom = pygame.Rect(int(x), bottom_y, PIPE_WIDTH, GROUND_Y - bottom_y)
        return top, bottom

    def _mark_crashed(self, now_mono: Optional[float] = None) -> None:
        if not self.game_over:
            self.game_over = True
            self.crash_mono = time.monotonic() if now_mono is None else float(now_mono)

    def bind_udp(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            if sys.platform != "win32":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.setblocking(False)
            sock.bind((self.udp_host, self.udp_port))
        except Exception:
            try:
                sock.close()
            except Exception:
                pass
            raise
        self._sock = sock
        self.udp_error = ""

    def try_bind_udp(self) -> bool:
        try:
            self.bind_udp()
            return True
        except OSError as exc:
            detail = exc.strerror or str(exc)
            self.udp_error = f"UDP :{self.udp_port} unavailable ({detail})"
            self.last_udp_label = "key-only"
            return False

    def close_udp(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    def jump(self, source: str = "key", now_mono: Optional[float] = None) -> bool:
        now = time.monotonic() if now_mono is None else float(now_mono)
        if self.game_over:
            if self.crash_mono > 0.0 and (now - self.crash_mono) < self.crash_grace_sec:
                return False
            self.reset_round()
        self.bird_vy = JUMP_VELOCITY
        if source != "key":
            self.udp_jumps += 1
            self.last_udp_time = now
            self.last_udp_label = source
        return True

    def poll_udp(self) -> bool:
        """Drain all queued datagrams per frame and coalesce into at most one jump."""
        udp_triggered = False
        label = "UDP"
        while self._sock is not None:
            try:
                data, _ = self._sock.recvfrom(256)
            except (BlockingIOError, OSError):
                break
            msg = data.decode("ascii", errors="ignore").strip().upper()
            if msg.startswith("JUMP"):
                udp_triggered = True
                label = msg.partition(":")[2] or "UDP"
        if udp_triggered:
            return self.jump(label)
        return False

    def step(self) -> None:
        if self.game_over:
            return
        self.frame += 1
        self.bird_vy = min(MAX_FALL_SPEED, self.bird_vy + GRAVITY)
        self.bird_y += self.bird_vy

        if self.frame % PIPE_SPAWN_FRAMES == 1:
            self.pipes.append((WIDTH + 20.0, random.randint(155, GROUND_Y - 155), False))

        if self.bird_y - BIRD_R <= 0:
            self.bird_y, self.bird_vy = float(BIRD_R), 0.0
        if self.bird_y + BIRD_R >= GROUND_Y:
            self.bird_y = float(GROUND_Y - BIRD_R)
            self._mark_crashed()

        hitbox = pygame.Rect(BIRD_X - BIRD_R + 3, int(self.bird_y) - BIRD_R + 3, (BIRD_R - 3) * 2, (BIRD_R - 3) * 2)
        kept = []
        for x, gap_y, scored in self.pipes:
            x -= PIPE_SPEED
            top, bottom = self.pipe_rects(x, gap_y)
            if hitbox.colliderect(top) or hitbox.colliderect(bottom):
                self._mark_crashed()
            elif not self.game_over and not scored and x + PIPE_WIDTH < BIRD_X:
                scored = True
                self.score += 1
                self.best_score = max(self.best_score, self.score)
            if x + PIPE_WIDTH > -10:
                kept.append((x, gap_y, scored))
        self.pipes = kept

    def draw(self, screen: pygame.Surface, big: pygame.font.Font, small: pygame.font.Font) -> None:
        screen.fill((22, 32, 52))
        pygame.draw.rect(screen, (30, 46, 74), (0, 360, WIDTH, GROUND_Y - 360))

        for x, gap_y, _ in self.pipes:
            top, bottom = self.pipe_rects(x, gap_y)
            pygame.draw.rect(screen, (46, 196, 118), top)
            pygame.draw.rect(screen, (33, 150, 90), (top.x - 3, max(0, top.height - 18), PIPE_WIDTH + 6, 18))
            pygame.draw.rect(screen, (46, 196, 118), bottom)
            pygame.draw.rect(screen, (33, 150, 90), (bottom.x - 3, bottom.y, PIPE_WIDTH + 6, 18))

        pygame.draw.rect(screen, (52, 68, 92), (0, GROUND_Y, WIDTH, HEIGHT - GROUND_Y))
        pygame.draw.line(screen, (94, 234, 212), (0, GROUND_Y), (WIDTH, GROUND_Y), 3)

        y = int(self.bird_y)
        bci_flash = time.monotonic() - self.last_udp_time < 0.18
        pygame.draw.circle(screen, (56, 189, 248) if bci_flash else (250, 204, 21), (BIRD_X, y), BIRD_R)
        pygame.draw.circle(screen, (255, 255, 255), (BIRD_X + 6, y - 5), 5)
        pygame.draw.circle(screen, (15, 23, 42), (BIRD_X + 8, y - 5), 2)
        pygame.draw.polygon(
            screen,
            (249, 115, 22),
            [(BIRD_X + BIRD_R - 2, y - 2), (BIRD_X + BIRD_R + 9, y + 2), (BIRD_X + BIRD_R - 2, y + 6)],
        )

        score = big.render(str(self.score), True, (248, 250, 252))
        screen.blit(score, (WIDTH // 2 - score.get_width() // 2, 24))

        if self.udp_error:
            hud_text = self.udp_error[:34]
            hud_bg = (185, 28, 28)
        else:
            hud_text = f"UDP {self.udp_port}  {self.last_udp_label}  ({self.udp_jumps})"
            hud_bg = (16, 185, 129) if bci_flash else (71, 85, 105)
        hud = small.render(hud_text, True, (255, 255, 255))
        pygame.draw.rect(
            screen,
            hud_bg,
            (12, 12, hud.get_width() + 16, 28),
            border_radius=6,
        )
        screen.blit(hud, (20, 18))
        best = small.render(f"best {self.best_score}", True, (203, 213, 225))
        screen.blit(best, (WIDTH - best.get_width() - 16, 18))

        if self.game_over:
            msg = big.render("blink or space to restart", True, (248, 113, 113))
            screen.blit(msg, (WIDTH // 2 - msg.get_width() // 2, HEIGHT // 2 - 24))
        pygame.display.flip()

    def run(self, max_frames: Optional[int] = None) -> int:
        pygame.init()
        frames = 0
        try:
            screen = pygame.display.set_mode((WIDTH, HEIGHT))
            pygame.display.set_caption("BCI Flappy Bird")
            clock = pygame.time.Clock()
            big = pygame.font.SysFont("consolas", 24, bold=True)
            small = pygame.font.SysFont("consolas", 14, bold=True)

            self.try_bind_udp()
            running = max_frames is None or max_frames > 0
            while running:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.KEYDOWN:
                        if event.key in (pygame.K_SPACE, pygame.K_UP):
                            self.jump()
                        elif event.key == pygame.K_ESCAPE:
                            running = False
                self.poll_udp()
                self.step()
                self.draw(screen, big, small)
                frames += 1
                if max_frames is not None and frames >= max_frames:
                    running = False
                clock.tick(FPS)
        finally:
            self.close_udp()
            pygame.quit()
        return frames


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="BCI Flappy Bird")
    parser.add_argument("--host", default=FLAPPY_UDP_HOST)
    parser.add_argument("--port", type=_port_number, default=FLAPPY_UDP_PORT)
    parser.add_argument("--max-frames", type=_non_negative_int, help="quit after N frames (>= 0)")
    args = parser.parse_args(argv)
    FlappyBCIGame(args.host, args.port).run(max_frames=args.max_frames)
    return 0


if __name__ == "__main__":
    sys.exit(main())
