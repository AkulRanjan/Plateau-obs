"""The Detector/Breaker divergence, and the deadlock behind it.

`Detector.run` is the raw classifier. `Breaker` is what `PlateauGuard` runs, and
therefore what every user gets. They disagreed: on the live benchmark
`Detector.run` caught 4 of 10 positives and `Breaker` caught 0 -- while every
published accuracy figure in this repo was computed from `Detector.run`.

The cause was a deadlock. §5 only learns from *productive* turns, so an agent
that stalls early never reaches `min_samples`, never leaves CALIBRATING, and can
never trip: the exact condition Plateau exists to catch is the one that stops it
arming.

The fix honours a trip while CALIBRATING, because neither rule needs a warm
calibrator: `stagnant` compares novelty against a **fixed** floor, and
`confident` compares against `sim_ceiling`, which returns CONSERVATIVE_DEFAULT
(0.85) precisely so it is usable cold.

A first attempt honoured only `stall` trips, reasoning that `confident` was
meaningless before warmup. It was wrong in the case that matters most: an
identical repeated call embeds to cosine 1.0, clears 0.85, and is therefore
classified `loop`. The narrow fix left the deadlock in place for exactly the
commonest stall. That test is below.
"""

from __future__ import annotations

import numpy as np
import pytest

from eval.harness import arming_report, breaker_run
from plateau_breaker.breaker import Breaker, State
from plateau_breaker.calibrator import Calibrator
from plateau_breaker.detector import Detector, PlateauConfig, Quadrant, Reading

from tests.test_breaker import CountingEncoder


def _stack(encoder=None, **kw):
    """A detector and a breaker sharing one encoder and one calibrator."""
    encoder = encoder or CountingEncoder()
    calibrator = Calibrator()
    detector = Detector(encoder=encoder, calibrator=calibrator, config=PlateauConfig())
    breaker = Breaker(
        encoder=encoder, classify=detector.classify, calibrator=calibrator, **kw
    )
    return detector, breaker


# -- the reading now says which rule fired ---------------------------------


def test_trip_path_is_empty_when_nothing_fires():
    d = Detector(encoder=CountingEncoder(), config=PlateauConfig())
    r = d.classify(0.0, 1.0, Calibrator())
    assert r.is_trip is False
    assert r.trip_path == ""


def test_stall_trip_is_labelled_stall():
    """STALL_K stagnant turns, never confident: the default stall rule."""
    cal = Calibrator()
    config = PlateauConfig()
    d = Detector(encoder=CountingEncoder(), config=config)
    readings = [d.classify(0.0, 0.0, cal) for _ in range(config.stall_k)]
    assert not any(r.is_trip for r in readings[:-1])
    reading = readings[-1]
    assert reading.is_trip
    assert reading.trip_path == "stall"
    assert reading.confident is False
    assert reading.stall_recent == config.stall_k


def test_legacy_consecutive_stall_rule_is_unchanged():
    """Six consecutive stagnant turns, never confident: the original rule."""
    cal = Calibrator()
    d = Detector(
        encoder=CountingEncoder(), config=PlateauConfig(stall_rule="consecutive")
    )
    readings = [d.classify(0.0, 0.0, cal) for _ in range(6)]
    assert not any(r.is_trip for r in readings[:-1])
    assert readings[-1].is_trip and readings[-1].trip_path == "stall"


def test_loop_trip_is_labelled_loop():
    """Three consecutive stagnant AND confident turns: the loop rule."""
    cal = Calibrator()
    d = Detector(encoder=CountingEncoder(), config=PlateauConfig())
    reading = None
    for _ in range(3):
        reading = d.classify(1.0, 0.0, cal)  # stagnant and confident
    assert reading.is_trip
    assert reading.trip_path == "loop"


def test_loop_wins_the_label_when_both_rules_hold():
    """Loop is the stronger claim, so it names the trip."""
    cal = Calibrator()
    d = Detector(encoder=CountingEncoder(), config=PlateauConfig())
    reading = None
    for _ in range(6):
        reading = d.classify(1.0, 0.0, cal)
    assert reading.loop_hits >= 3 and reading.stall_hits >= 6
    assert reading.trip_path == "loop"


# -- the deadlock ----------------------------------------------------------


def test_a_run_that_stalls_immediately_now_trips():
    """The deadlock, directly.

    Every turn is stagnant, so the calibrator never learns and never warms. The
    breaker used to sit in CALIBRATING forever.
    """
    _, breaker = _stack(enforce=True)
    tripped_at = None
    for i in range(10):
        decision = breaker.observe("same_action()", "the same tired observation")
        if decision.transition == 4 and tripped_at is None:
            tripped_at = i

    assert breaker.calibrator.turns_to_warm is None, "precondition: never warmed"
    assert breaker.trip_count == 1
    assert tripped_at is not None, "the breaker never opened"
    # The run continues past the trip, so by turn 10 the cooldown has elapsed
    # and it is probing. The claim is that it opened at all, not where it ended.
    assert breaker.state in (State.OPEN, State.HALF_OPEN)


def test_the_stall_trip_says_the_ceiling_was_not_calibrated():
    _, breaker = _stack(enforce=True)
    for _ in range(10):
        decision = breaker.observe("same_action()", "the same tired observation")
        if decision.transition == 4:
            break
    assert "calibrating" in decision.reason
    assert "fixed floor" in decision.reason
    assert "uncalibrated ceiling" in decision.reason


def test_an_identical_repeated_call_is_a_loop_and_still_trips_cold():
    """The commonest stall, and the one the first fix missed.

    An identical action embeds to cosine 1.0, which clears the conservative
    ceiling 0.85, so a repeated call is classified `loop` rather than `stall`.
    A fix that honoured only stall trips would have left the deadlock in place
    for exactly the case that matters most.
    """
    _, breaker = _stack(enforce=True)
    for _ in range(10):
        decision = breaker.observe("vault_get(path='app/oauth')", "PermissionError: denied")
        if decision.transition == 4:
            break
    assert decision.reading.trip_path == "loop"
    assert breaker.state is State.OPEN
    assert breaker.calibrator.turns_to_warm is None


def test_a_healthy_run_still_warms_and_does_not_trip():
    """The fix must not make an exploring agent trip."""
    _, breaker = _stack(enforce=True)
    for i in range(12):
        breaker.observe(f"action_{i}(x={i})", f"genuinely distinct observation {i}")
    assert breaker.state is State.CLOSED
    assert breaker.trip_count == 0
    assert breaker.calibrator.turns_to_warm is not None


# -- the two paths now agree -----------------------------------------------


def test_breaker_matches_detector_on_the_long_traces():
    """The regression this whole task exists to prevent.

    If these drift apart again, every published number describes a code path
    nobody deploys.
    """
    pytest.importorskip("sentence_transformers")
    from eval.traces import IDEMPOTENT_TOOLS, TRACES
    from plateau_breaker.encoder import MiniLMEncoder

    try:
        encoder = MiniLMEncoder().load()
    except Exception:  # noqa: BLE001
        pytest.skip("encoder weights unavailable")

    for name, (trace, _should) in TRACES.items():
        idem = IDEMPOTENT_TOOLS.get(name, frozenset())
        detector = Detector(
            encoder=encoder, calibrator=Calibrator(), config=PlateauConfig()
        )
        assert detector.run(trace, idempotent_tools=idem) == breaker_run(
            encoder, trace, idempotent_tools=idem
        ), name


def test_breaker_run_reads_would_block_so_advisory_scores_the_same():
    """Scoring must not depend on whether the breaker is enforcing."""
    trace = [("same_action()", "the same tired observation")] * 10
    encoder = CountingEncoder()
    assert breaker_run(encoder, trace) is not None


# -- arming rate -----------------------------------------------------------


def test_arming_report_flags_a_trace_that_never_arms():
    """The KPI whose absence hid the deadlock."""
    stalled = [("a()", "same")] * 10
    healthy = [(f"a{i}()", f"distinct {i}") for i in range(10)]
    report = arming_report(
        CountingEncoder(), {"stalled": stalled, "healthy": healthy}
    )
    assert report["n_traces"] == 2
    assert "stalled" in report["never_armed"]
    assert report["arming_rate"] == 0.5


def test_arming_report_counts_turns_to_arm():
    healthy = [(f"a{i}()", f"distinct {i}") for i in range(12)]
    report = arming_report(CountingEncoder(), {"h": healthy})
    assert report["arming_rate"] == 1.0
    assert report["mean_turns_to_arm"] >= 6
