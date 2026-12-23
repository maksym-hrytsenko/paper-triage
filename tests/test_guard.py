from __future__ import annotations

from datetime import time

from paper_triage.config import NightlyConfig
from paper_triage.nightly.guard import (
    Guard,
    MachineState,
    in_window,
    parse_batt,
    parse_lid,
    parse_sleep_disabled,
    parse_therm,
    preflight_problems,
)

BATT_AC = """Now drawing from 'AC Power'
 -InternalBattery-0 (id=1)\t100%; charged; 0:00 remaining present: true"""
BATT_BAT = """Now drawing from 'Battery Power'
 -InternalBattery-0 (id=1)\t42%; discharging; 3:10 remaining present: true"""


def test_parse_batt() -> None:
    assert parse_batt(BATT_AC) == (True, 100)
    assert parse_batt(BATT_BAT) == (False, 42)
    assert parse_batt("") == (None, None)


def test_parse_therm() -> None:
    assert parse_therm("Note: No thermal warning level has been recorded") == 100
    assert (
        parse_therm("CPU Power notify\n\tCPU_Scheduler_Limit \t= 100\n\tCPU_Speed_Limit \t= 63")
        == 63
    )


def test_parse_sleep_and_lid() -> None:
    assert parse_sleep_disabled(" SleepDisabled\t\t1\n sleep 1") is True
    assert parse_sleep_disabled(" SleepDisabled\t\t0") is False
    assert parse_lid('| "AppleClamshellState" = Yes') is True
    assert parse_lid('| "AppleClamshellState" = No') is False


def test_window_crossing_midnight() -> None:
    assert in_window(time(1, 0), "23:00", "07:00")
    assert in_window(time(23, 30), "23:00", "07:00")
    assert not in_window(time(12, 0), "23:00", "07:00")
    assert in_window(time(2, 0), "00:30", "07:00")
    assert not in_window(time(0, 10), "00:30", "07:00")


def test_preflight_problems() -> None:
    cfg = NightlyConfig()
    ok = MachineState(True, 100, 100, True, True)
    assert preflight_problems(ok, cfg) == []
    battery = MachineState(False, 50, 100, True, False)
    problems = preflight_problems(battery, cfg)
    assert any("AC" in p for p in problems) and any("battery" in p for p in problems)
    hot = MachineState(True, 100, 60, True, False)
    assert any("thermal" in p for p in preflight_problems(hot, cfg))


def test_guard_deadline_and_stop_request() -> None:
    guard = Guard(NightlyConfig(check_every_s=10_000), max_minutes=0)
    assert guard.should_stop() == "time budget used up"
    guard2 = Guard(NightlyConfig(check_every_s=10_000), max_minutes=10)
    guard2._last_check = float("inf")  # skip the machine check
    assert guard2.should_stop() is None
    guard2.request_stop("signal SIGTERM")
    assert guard2.should_stop() == "signal SIGTERM"
