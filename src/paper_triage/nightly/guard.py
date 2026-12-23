"""Safety checks for unattended night runs on a MacBook (no sudo needed).

- power: `pmset -g batt` (on AC? battery %)
- thermal: `pmset -g therm` (CPU_Speed_Limit < 100 means macOS is throttling)
- sleep: `pmset -g` (SleepDisabled = 1 when the Ajar menu-bar app keeps the Mac
  awake with the lid closed) and `ioreg` (AppleClamshellState = lid closed)
- a time window and a hard deadline; SIGTERM/SIGINT request a clean stop

The trainer calls `Guard.should_stop()` between steps; when it returns a reason,
the trainer writes a checkpoint and exits, and the next night resumes from it.
"""

from __future__ import annotations

import logging
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from datetime import time as dtime
from types import FrameType

from paper_triage.config import NightlyConfig

log = logging.getLogger(__name__)


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


@dataclass(frozen=True)
class MachineState:
    on_ac: bool | None
    battery_pct: int | None
    cpu_speed_limit: int | None
    sleep_disabled: bool | None
    lid_closed: bool | None

    def as_dict(self) -> dict[str, object]:
        return {
            "on_ac": self.on_ac,
            "battery_pct": self.battery_pct,
            "cpu_speed_limit": self.cpu_speed_limit,
            "sleep_disabled": self.sleep_disabled,
            "lid_closed": self.lid_closed,
        }


def parse_batt(text: str) -> tuple[bool | None, int | None]:
    if not text:
        return None, None
    on_ac = "AC Power" in text
    match = re.search(r"(\d{1,3})%", text)
    return on_ac, int(match.group(1)) if match else None


def parse_therm(text: str) -> int | None:
    match = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", text)
    if match:
        return int(match.group(1))
    # "No thermal warning level has been recorded" = no throttling.
    return 100 if "No thermal warning level" in text or "No CPU power status" in text else None


def parse_sleep_disabled(text: str) -> bool | None:
    match = re.search(r"SleepDisabled\s+(\d)", text)
    return match.group(1) == "1" if match else None


def parse_lid(text: str) -> bool | None:
    match = re.search(r'"AppleClamshellState"\s*=\s*(Yes|No)', text)
    return match.group(1) == "Yes" if match else None


def read_machine_state() -> MachineState:
    if sys.platform != "darwin":
        return MachineState(None, None, None, None, None)
    on_ac, pct = parse_batt(_run(["pmset", "-g", "batt"]))
    return MachineState(
        on_ac=on_ac,
        battery_pct=pct,
        cpu_speed_limit=parse_therm(_run(["pmset", "-g", "therm"])),
        sleep_disabled=parse_sleep_disabled(_run(["pmset", "-g"])),
        lid_closed=parse_lid(_run(["ioreg", "-r", "-k", "AppleClamshellState", "-d", "4"])),
    )


def in_window(now: dtime, start: str, end: str) -> bool:
    s = dtime.fromisoformat(start)
    e = dtime.fromisoformat(end)
    return s <= now < e if s <= e else (now >= s or now < e)  # window may cross midnight


def preflight_problems(state: MachineState, cfg: NightlyConfig) -> list[str]:
    problems = []
    if cfg.require_ac_power and state.on_ac is False:
        problems.append("not on AC power")
    if (
        state.battery_pct is not None
        and state.on_ac is False
        and state.battery_pct < cfg.min_battery_pct
    ):
        problems.append(f"battery {state.battery_pct}% < {cfg.min_battery_pct}%")
    if state.cpu_speed_limit is not None and state.cpu_speed_limit < cfg.min_cpu_speed_limit:
        problems.append(f"thermal throttling: CPU speed limit {state.cpu_speed_limit}%")
    return problems


class Guard:
    """Decides when a long run must stop: deadline, signals, power or heat."""

    def __init__(
        self,
        cfg: NightlyConfig,
        max_minutes: float | None = None,
    ) -> None:
        self.cfg = cfg
        minutes = max_minutes if max_minutes is not None else cfg.max_minutes
        self.deadline = time.monotonic() + 60 * minutes
        self._last_check = 0.0
        self._stop_reason: str | None = None
        self._installed = False

    def install_signal_handlers(self) -> None:
        def handler(signum: int, _frame: FrameType | None) -> None:
            self._stop_reason = f"signal {signal.Signals(signum).name}"
            log.warning("received %s: will checkpoint and stop", self._stop_reason)

        signal.signal(signal.SIGTERM, handler)
        signal.signal(signal.SIGINT, handler)
        self._installed = True

    def request_stop(self, reason: str) -> None:
        self._stop_reason = reason

    def remaining_s(self) -> float:
        return self.deadline - time.monotonic()

    def should_stop(self) -> str | None:
        if self._stop_reason:
            return self._stop_reason
        if time.monotonic() >= self.deadline:
            return "time budget used up"
        now = time.monotonic()
        if now - self._last_check >= self.cfg.check_every_s:
            self._last_check = now
            problems = preflight_problems(read_machine_state(), self.cfg)
            if problems:
                return "; ".join(problems)
        return None


def is_night(cfg: NightlyConfig, now: datetime | None = None) -> bool:
    current = (now or datetime.now()).time()
    return in_window(current, cfg.window_start, cfg.window_end)
