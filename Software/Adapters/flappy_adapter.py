"""Flappy Bird output: send a jump on BLINK rising edges over local UDP, optionally press Space."""

import math
import socket
import threading
import time
from typing import Any, Dict, Optional, Sequence

from adapters.base import OutputAdapter
from config import FLAPPY_COOLDOWN_SECONDS, FLAPPY_UDP_HOST, FLAPPY_UDP_PORT, STATE_BLINK


class FlappyAdapter(OutputAdapter):
    name = "FLAPPY"

    def __init__(
        self,
        udp_host: str = FLAPPY_UDP_HOST,
        udp_port: int = FLAPPY_UDP_PORT,
        cooldown_sec: float = FLAPPY_COOLDOWN_SECONDS,
        trigger_states: Optional[Sequence[str]] = None,
        enable_udp: bool = True,
        enable_keyboard: bool = False,
    ) -> None:
        if isinstance(udp_port, bool) or not isinstance(udp_port, int) or not (1 <= udp_port <= 65535):
            raise ValueError(f"udp_port must be an integer in 1..65535, got {udp_port!r}")
        if isinstance(cooldown_sec, bool) or not math.isfinite(float(cooldown_sec)):
            raise ValueError(f"cooldown_sec must be a finite float, got {cooldown_sec!r}")
        port = int(udp_port)
        self.udp_host = udp_host
        self.udp_port = port
        self.cooldown_sec = max(0.05, float(cooldown_sec))
        default_triggers = (STATE_BLINK,) if trigger_states is None else trigger_states
        self.trigger_states = {s.upper() for s in default_triggers}
        self.enable_udp = bool(enable_udp)
        self.enable_keyboard = bool(enable_keyboard)

        self._lock = threading.Lock()
        self._sock: Optional[socket.socket] = None
        self._keyboard: Optional[Any] = None
        self._space: Optional[Any] = None
        self._running = False
        self._estop_latched = False
        self._prev_state = ""
        self._last_jump = -math.inf
        self._last_error = ""
        self.jump_count = 0
        self.last_trigger_state = "-"

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._estop_latched = False
            self._prev_state = ""
            self._last_error = ""
            self.last_trigger_state = "-"
            if self._sock is not None:
                try:
                    self._sock.close()
                except Exception:
                    pass
                self._sock = None
            if self.enable_udp:
                try:
                    self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                    self._sock.setblocking(False)
                except Exception as exc:
                    self._sock = None
                    self._last_error = f"UDP socket: {exc}"
            if self.enable_keyboard:
                try:
                    from pynput.keyboard import Controller, Key  # imported lazily; needs a desktop session

                    self._keyboard, self._space = Controller(), Key.space
                except Exception as exc:
                    self._keyboard = None
                    self._space = None
                    self._last_error = f"keyboard: {exc}"
            self._running = True

    def stop(self) -> None:
        with self._lock:
            self._running = False
            self._prev_state = ""
            sock = self._sock
            self._sock = None
            self._keyboard = None
            self._space = None
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass

    def emergency_stop(self) -> None:
        with self._lock:
            self._estop_latched = True
            self._prev_state = ""
            self.last_trigger_state = "estop"

    def clear_emergency_stop(self) -> None:
        with self._lock:
            self._estop_latched = False
            self._prev_state = ""
            if self.last_trigger_state == "estop":
                self.last_trigger_state = "-"

    def on_bci_update(self, state: str, safety_ok: bool, confidence: float, metrics: Dict[str, Any]) -> None:
        if not safety_ok:
            with self._lock:
                self._prev_state = ""
                if not self._estop_latched:
                    self.last_trigger_state = "blocked"
            return

        norm = state.upper() if isinstance(state, str) else ""
        in_trigger = norm in self.trigger_states

        now = time.monotonic()
        with self._lock:
            if self._estop_latched:
                self._prev_state = ""
                return
            if self.last_trigger_state == "blocked":
                self.last_trigger_state = "-"
            prev_state = self._prev_state
            self._prev_state = norm
            if not in_trigger:
                return
            # Strict rising-edge gating + cooldown guarantees one jump per distinct blink.
            if not self._running or prev_state == norm or (now - self._last_jump < self.cooldown_sec):
                return
            sock = self._sock
            kb = self._keyboard
            space = self._space
            if sock is None and kb is None:
                return
            prev_jump = self._last_jump
            self._last_jump = now

        delivered = False
        err_msg = ""
        if sock is not None:
            try:
                sock.sendto(f"JUMP:{norm}".encode("ascii"), (self.udp_host, self.udp_port))
                delivered = True
            except Exception as exc:
                err_msg = f"UDP send: {exc}"
        if kb is not None and space is not None:
            try:
                kb.press(space)
                kb.release(space)
                delivered = True
            except Exception as exc:
                err_msg = f"keyboard: {exc}"

        with self._lock:
            if not self._running:
                return
            if err_msg:
                self._last_error = err_msg
            if delivered:
                self.jump_count += 1
                self.last_trigger_state = norm
            else:
                self._last_jump = prev_jump
                self._prev_state = ""

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "running": self._running,
                "estop_latched": self._estop_latched,
                "jump_count": self.jump_count,
                "last_trigger": self.last_trigger_state,
                "udp_target": f"{self.udp_host}:{self.udp_port}",
                "keyboard_enabled": self._keyboard is not None,
                "last_error": self._last_error,
            }
