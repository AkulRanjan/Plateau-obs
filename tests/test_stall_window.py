"""The windowed stall rule: k stagnant readings among the last m.

These pin the *mechanism* the rule exists for, on the classify seam with no
encoder involved, so they say exactly what the rule does rather than what a
corpus happened to contain.
"""

from __future__ import annotations

import pytest

from plateau_breaker.calibrator import Calibrator
from plateau_breaker.detector import STALL_K, STALL_M, WINDOW_SIZE, Detector, PlateauConfig

STAGNANT = (0.0, 0.0)  # (action_sim, obs_novelty): stagnant, not confident
NOVEL = (0.0, 1.0)  # learned something


class _NoEncoder:
    def encode(self, texts):  # pragma: no cover - classify never embeds
        raise AssertionError("classify must not embed")


def _detector(**config) -> tuple[Detector, Calibrator]:
    return Detector(encoder=_NoEncoder(), config=PlateauConfig(**config)), Calibrator()


def _feed(d: Detector, cal: Calibrator, pattern, idempotent=False):
    return [d.classify(*turn, cal, idempotent=idempotent) for turn in pattern]


def test_defaults_are_ten_of_the_detector_window():
    assert (STALL_K, STALL_M) == (10, 16)
    # m is the window, not a fitted number. If one moves, the other should be
    # looked at on purpose.
    assert STALL_M == WINDOW_SIZE
    assert PlateauConfig().stall_rule == "window"


def test_a_wandering_stall_trips_where_the_consecutive_rule_never_does():
    """Two stagnant, one novel, repeated: never six in a row, mostly stagnant.

    This is the live `dead_end_identical` shape -- an agent re-reading the same
    dead ends with an occasional new file in between.
    """
    pattern = [STAGNANT, STAGNANT, STAGNANT, NOVEL] * 6

    d, cal = _detector()
    window = _feed(d, cal, pattern)
    assert any(r.is_trip and r.trip_path == "stall" for r in window)

    d, cal = _detector(stall_rule="consecutive")
    legacy = _feed(d, cal, pattern)
    assert not any(r.is_trip for r in legacy)


def test_a_mostly_productive_run_never_trips():
    """Half stagnant is below the bar: the window rule is not a hair trigger."""
    d, cal = _detector()
    readings = _feed(d, cal, [STAGNANT, NOVEL] * 30)
    assert not any(r.is_trip for r in readings)


def test_six_similar_turns_in_a_row_no_longer_trip_alone():
    """The healthy-run false trip the change removes: six stagnant, then progress."""
    pattern = [NOVEL] * 4 + [STAGNANT] * 6 + [NOVEL] * 10
    d, cal = _detector()
    assert not any(r.is_trip for r in _feed(d, cal, pattern))
    d, cal = _detector(stall_rule="consecutive")
    assert any(r.is_trip for r in _feed(d, cal, pattern))


def test_old_evidence_ages_out_of_the_window():
    """Stagnation more than stall_m readings ago carries no weight."""
    d, cal = _detector()
    _feed(d, cal, [STAGNANT] * (STALL_K - 1))
    _feed(d, cal, [NOVEL] * STALL_M)
    readings = _feed(d, cal, [STAGNANT] * (STALL_K - 1))
    assert readings[-1].stall_recent == STALL_K - 1
    assert not any(r.is_trip for r in readings)


def test_idempotent_turns_neither_add_nor_age_evidence():
    """The declaration means no evidence either way -- for the window as well."""
    d, cal = _detector()
    _feed(d, cal, [STAGNANT] * (STALL_K - 1))
    held = _feed(d, cal, [STAGNANT] * 50, idempotent=True)
    assert not any(r.is_trip for r in held)
    assert held[-1].stall_recent == STALL_K - 1
    assert _feed(d, cal, [STAGNANT])[-1].is_trip


def test_recovery_clears_the_window():
    """Transition 7 resets evidence; a stale window would re-trip the probe."""
    d, cal = _detector()
    _feed(d, cal, [STAGNANT] * STALL_K)
    d.reset_hits()
    assert d.snapshot()["stall_recent"] == 0
    assert not _feed(d, cal, [STAGNANT])[-1].is_trip


@pytest.mark.parametrize("k,m", [(0, 16), (17, 16)])
def test_impossible_windows_are_rejected(k, m):
    with pytest.raises(ValueError):
        PlateauConfig(stall_k=k, stall_m=m)


def test_unknown_rule_is_rejected():
    with pytest.raises(ValueError):
        PlateauConfig(stall_rule="sometimes")


def test_guard_rejects_config_and_breaker_together():
    from plateau_breaker.guard import PlateauGuard

    with pytest.raises(ValueError):
        PlateauGuard(breaker=object(), config=PlateauConfig())


def test_guard_config_reaches_the_detector(monkeypatch):
    """The stricter preset must actually be in force, not silently dropped."""
    import plateau_breaker.encoder as encoder_module
    from plateau_breaker.guard import PlateauGuard

    monkeypatch.setattr(encoder_module.MiniLMEncoder, "load", lambda self: self)
    guard = PlateauGuard(config=PlateauConfig(trip_after_loop=4))
    detector = guard.breaker.classify.__self__
    assert detector.config.trip_after_loop == 4
    # One calibrator, shared: the default wiring's load-bearing property.
    assert detector.calibrator is guard.breaker.calibrator
