"""Advisory mode, and the idempotent declaration reaching the live path.

Two changes made when Plateau was packaged as a product:

* ``enforce`` defaults to False. On 148 real TRAIL traces Plateau measures
  recall 0.67 at false-trip 0.38, so a blocking default would halt more than
  a third of healthy runs. The state machine is unchanged; only the answer handed
  back to the caller is.
* ``idempotent`` now reaches ``classify`` through ``Breaker.observe``. It was
  previously reachable only via ``Detector.evaluate``/``run`` -- the offline
  eval harness -- which meant the one mechanism that takes false-trip from 0.50
  to 0.00 on the synthetic traces could not be used by any live agent.
"""

from __future__ import annotations

import pytest

from plateau_breaker.breaker import Breaker, State
from plateau_breaker.detector import Quadrant, Reading

from tests.test_breaker import (
    CountingEncoder,
    always_trip,
    never_trip,
    warm_up,
)


def make(classify=never_trip, **kwargs) -> Breaker:
    kwargs.setdefault("trip_after", 3)
    return Breaker(encoder=CountingEncoder(), classify=classify, **kwargs)


def drive_to_trip(breaker: Breaker):
    """Warm up, then force the machine to open. Returns the opening decision."""
    warm_up(breaker)
    breaker.classify = always_trip
    decision = None
    for _ in range(breaker.trip_after):
        decision = breaker.observe("stuck_action", "same tired observation")
    return decision


# -- the default ------------------------------------------------------------


def test_advisory_is_the_default():
    """The product decision, pinned. Changing it is a breaking change."""
    breaker = Breaker(encoder=CountingEncoder(), classify=never_trip)
    assert breaker.enforce is False


def test_advisory_never_blocks_even_when_it_trips():
    breaker = make(enforce=False)
    decision = drive_to_trip(breaker)

    assert decision.transition == 4, "the machine must still open"
    assert decision.state is State.OPEN
    assert decision.allowed is True, "advisory mode must not stop the agent"
    assert decision.would_block is True, "but it must say what it would have done"


def test_enforcing_blocks():
    breaker = make(enforce=True)
    decision = drive_to_trip(breaker)

    assert decision.allowed is False
    assert decision.would_block is True


def test_would_block_is_the_inverse_of_allowed_when_enforcing():
    breaker = make(enforce=True)
    warm_up(breaker)
    breaker.classify = always_trip
    for _ in range(6):
        decision = breaker.observe("stuck", "stuck")
        assert decision.would_block is (not decision.allowed)


def test_advisory_reports_reason_and_message_like_enforcing():
    """Advisory is not a quiet mode -- the diagnosis must survive intact."""
    breaker = make(enforce=False)
    decision = drive_to_trip(breaker)

    assert decision.reason, "I1: an OPEN decision carries a reason"
    assert decision.message, "I1: an OPEN decision carries a §7 message"
    assert decision.reading is not None


def test_the_state_machine_is_identical_in_both_modes():
    """enforce must change the answer, never the machine."""
    advisory = make(enforce=False)
    enforcing = make(enforce=True)

    for breaker in (advisory, enforcing):
        warm_up(breaker)
        breaker.classify = always_trip
        for _ in range(breaker.trip_after + 4):
            breaker.observe("stuck_action", "same tired observation")

    assert advisory.transitions == enforcing.transitions
    assert advisory.trip_count == enforcing.trip_count
    assert advisory.state is enforcing.state


def test_advisory_still_performs_zero_embedding_while_open():
    """I2 survives advisory mode.

    Advisory changes what the caller is told, not what the breaker does, so a
    tripped breaker is still free. This was worth pinning because the obvious
    implementation -- keep observing so the agent can be tracked -- would have
    quietly cost an embedding per turn while OPEN.
    """
    breaker = make(enforce=False)
    drive_to_trip(breaker)
    assert breaker.state is State.OPEN

    before = breaker.encoder.n_encode_calls
    decision = breaker.observe("anything", "at all")
    assert decision.transition == 5, "still cooling down"
    assert breaker.encoder.n_encode_calls == before, "OPEN must not embed"
    assert decision.embedded is False


def test_advisory_recovers_through_the_probe_like_enforcing():
    """The agent kept running, so recovery must still work end to end."""
    breaker = make(enforce=False)
    drive_to_trip(breaker)

    breaker.classify = never_trip
    breaker.observe("cooldown turn", "")          # transition 5
    breaker.observe("probe", "")                   # transition 6, allows a probe
    decision = breaker.observe("fresh_action", "genuinely new information here")

    assert decision.transition == 7
    assert breaker.state is State.CLOSED
    assert decision.would_block is False


# -- the on_trip hook -------------------------------------------------------


def test_on_trip_fires_when_the_breaker_opens():
    seen = []
    breaker = make(enforce=False, on_trip=seen.append)
    drive_to_trip(breaker)

    assert len(seen) == 1
    assert seen[0].transition == 4
    assert seen[0].would_block is True


def test_on_trip_fires_once_per_opening_not_once_per_refused_turn():
    """A long cooldown must not spam the hook."""
    seen = []
    breaker = make(enforce=True, on_trip=seen.append, cooldown_turns=4)
    drive_to_trip(breaker)
    for _ in range(3):
        breaker.observe("blocked", "blocked")

    assert len(seen) == 1, "transition 5 is a refusal, not an opening"


def test_on_trip_fires_in_enforcing_mode_too():
    seen = []
    breaker = make(enforce=True, on_trip=seen.append)
    drive_to_trip(breaker)
    assert len(seen) == 1


# -- the idempotent declaration --------------------------------------------


class SpyClassifier:
    """Records what the breaker passed for ``idempotent``."""

    def __init__(self) -> None:
        self.calls: list[bool] = []

    def __call__(self, action_sim, obs_novelty, calibrator, idempotent=False,
                 causal_repeat=False):
        self.calls.append(idempotent)
        return Reading(
            action_sim, obs_novelty, quadrant=Quadrant.EXPLORE, is_trip=False
        )


def test_idempotent_declaration_reaches_the_classifier():
    """The gap this closed: reachable from the harness, not from a live agent."""
    spy = SpyClassifier()
    breaker = Breaker(
        encoder=CountingEncoder(),
        classify=spy,
        idempotent_tools={"check_build_status"},
    )

    breaker.observe("check_build_status(job='ci')", "still running")
    breaker.observe("read_file(path='a.txt')", "contents")

    assert spy.calls == [True, False]


def test_tool_name_is_the_leading_token_like_detector_run():
    spy = SpyClassifier()
    breaker = Breaker(
        encoder=CountingEncoder(), classify=spy, idempotent_tools={"poll"}
    )

    breaker.observe("poll(x=1)", "o")
    breaker.observe("poll", "o")
    breaker.observe("polling(x=1)", "o")  # must not match by prefix

    assert spy.calls == [True, True, False]


def test_no_declaration_means_nothing_is_idempotent():
    spy = SpyClassifier()
    breaker = Breaker(encoder=CountingEncoder(), classify=spy)

    breaker.observe("check_build_status()", "still running")

    assert spy.calls == [False]


def test_a_declared_poller_does_not_trip_the_live_breaker():
    """The end-to-end point of the declaration.

    healthy_poller is the trace that false-trips Plateau on the synthetic long
    traces (0.50 -> 0.00 once declared). Before this change a live agent had no
    way to make that declaration.
    """
    from plateau_breaker.calibrator import Calibrator
    from plateau_breaker.detector import Detector, PlateauConfig

    encoder = CountingEncoder()
    calibrator = Calibrator()
    detector = Detector(encoder=encoder, calibrator=calibrator, config=PlateauConfig())
    breaker = Breaker(
        encoder=encoder,
        classify=detector.classify,
        calibrator=calibrator,
        enforce=True,
        idempotent_tools={"check_build_status"},
    )

    for i in range(6):
        breaker.observe(f"setup_{i}(x={i})", f"distinct observation {i}")
    for _ in range(30):
        decision = breaker.observe("check_build_status(job='ci')", "still running")
        assert decision.allowed, "a declared poller must never be refused"

    assert breaker.trip_count == 0


def test_guard_passes_idempotent_tools_through():
    from plateau_breaker.guard import PlateauGuard

    spy = SpyClassifier()
    breaker = Breaker(
        encoder=CountingEncoder(), classify=spy, idempotent_tools={"poll"}
    )
    guard = PlateauGuard(breaker=breaker)

    guard.after_tool("poll(x=1)", "same")

    assert spy.calls == [True]


# -- the guard's own defaults ----------------------------------------------


def test_guard_is_advisory_by_default():
    spy = SpyClassifier()
    breaker = Breaker(encoder=CountingEncoder(), classify=spy)
    from plateau_breaker.guard import PlateauGuard

    assert PlateauGuard(breaker=breaker).enforcing is False


def test_guard_before_tool_is_a_noop_while_closed():
    from plateau_breaker.guard import PlateauGuard

    breaker = make(enforce=True)
    guard = PlateauGuard(breaker=breaker)
    warm_up(breaker)

    before = breaker.encoder.n_encode_calls
    assert guard.before_tool("anything") is None
    assert breaker.encoder.n_encode_calls == before
