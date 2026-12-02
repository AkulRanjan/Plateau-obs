"""Action -> outcome causality: `config.causal_repeat`.

`exact_args` -- fifty lines, no embeddings, no calibrator -- measures false-trip
0.2308 on TRAIL against Plateau's 0.5385 at comparable recall (previous stall
rule; 0.3846 under the windowed one). It wins on one
fact Plateau discards: an action that produces an identical result is
*unambiguous*, where cosine >= ceiling is a soft guess.

This links the two halves Plateau otherwise scores separately. "The environment
stopped responding differently to what I do" is what a stall actually is, and
neither dial says it alone.

**Off by default.** It was designed against TRAIL and the live corpus, so
enabling it on their evidence would be tuning on the test set. These tests pin
the mechanism; whether it earns the default is a measurement, not a preference.
"""

from __future__ import annotations

import pytest

from plateau_breaker.breaker import Breaker
from plateau_breaker.calibrator import Calibrator
from plateau_breaker.detector import Detector, PlateauConfig

from tests.test_breaker import CountingEncoder


def _detector(**kw):
    return Detector(
        encoder=CountingEncoder(),
        calibrator=Calibrator(),
        config=PlateauConfig(**kw),
    )


# -- the switch -------------------------------------------------------------


def test_it_is_off_by_default():
    """Pinned. Turning it on changes published numbers and must be deliberate."""
    assert PlateauConfig().causal_repeat is False


def test_the_cache_costs_nothing_when_off():
    d = _detector()
    for _ in range(5):
        assert d.note_outcome("same()", "same result") is False
    assert d._outcome_cache == {}, "no bookkeeping unless asked for"


def test_the_label_names_the_variant():
    assert PlateauConfig(causal_repeat=True).label == "plateau_causal"
    assert PlateauConfig().label == "plateau"


# -- the mechanism ----------------------------------------------------------


def test_a_repeated_action_with_a_repeated_result_is_a_causal_repeat():
    d = _detector(causal_repeat=True)
    assert d.note_outcome("vault_get(path='a')", "denied") is False, "first sighting"
    assert d.note_outcome("vault_get(path='a')", "denied") is True


def test_the_same_action_with_a_new_result_is_not():
    """The environment answered differently, so something was learned."""
    d = _detector(causal_repeat=True)
    d.note_outcome("poll()", "pending")
    assert d.note_outcome("poll()", "complete") is False


def test_a_different_action_with_the_same_result_is_not():
    """Two tools can legitimately agree. That is not a causal loop."""
    d = _detector(causal_repeat=True)
    d.note_outcome("grep(pattern='x')", "No results found.")
    assert d.note_outcome("search(query='y')", "No results found.") is False


def test_matching_ignores_only_whitespace():
    d = _detector(causal_repeat=True)
    d.note_outcome("read_file(path='a')", "line one\n  line two")
    assert d.note_outcome("read_file(path='a')", "line one line two") is True
    assert d.note_outcome("read_file(path='a')", "line one line THREE") is False


def test_arguments_distinguish_actions_unlike_exact_args():
    """`exact_args` keys on tool name plus serialised args and is brittle to
    argument order. Keying on the rendered action -- which sorts its args -- is
    both stricter and stabler."""
    d = _detector(causal_repeat=True)
    d.note_outcome("read_file(path='a')", "contents of a")
    assert d.note_outcome("read_file(path='b')", "contents of a") is False


# -- effect on the verdict --------------------------------------------------


def test_a_causal_repeat_forces_stagnant_over_the_encoder():
    """The point of the whole feature.

    High novelty says "new information". The cache says this exact action
    already produced this exact result. The cache is right.
    """
    d = _detector(causal_repeat=True)
    reading = d.classify(0.0, 1.0, Calibrator(), causal_repeat=True)
    assert reading.stagnant is True
    assert reading.causal_repeat is True


def test_it_only_ever_adds_stagnation_never_removes_it():
    """A turn already stagnant by novelty stays stagnant."""
    d = _detector(causal_repeat=True)
    assert d.classify(0.0, 0.0, Calibrator(), causal_repeat=False).stagnant is True


def test_it_sees_a_loop_longer_than_the_window():
    """The structural limit it closes, and the honest version of the claim.

    Both dials are `max_cosine` against the last `window_size` turns, so a
    repetition whose period exceeds the window is invisible to them -- the
    earlier occurrence is simply not in memory, and no threshold can compensate.
    That is documented on WINDOW_SIZE and is why window_size was the only
    load-bearing parameter of the five.

    The outcome cache has no such horizon. A 20-long cycle against a window of
    16 is structurally undetectable by novelty and trivially detectable by "this
    action already produced this result".
    """
    period = 20
    assert period > PlateauConfig().window_size
    cycle = [(f"step_{i}()", f"result {i}") for i in range(period)]
    trace = cycle * 4

    plain = Detector(
        encoder=CountingEncoder(), calibrator=Calibrator(), config=PlateauConfig()
    )
    causal = Detector(
        encoder=CountingEncoder(),
        calibrator=Calibrator(),
        config=PlateauConfig(causal_repeat=True),
    )

    assert plain.run(trace) is None, "beyond the window, novelty cannot see it"
    assert causal.run(trace) is not None, "the cache has no horizon"


def test_a_healthy_batch_is_untouched():
    """Every turn is a different action with a different result, so the cache
    never reports a repeat and the GRIND quadrant is unaffected."""
    d = _detector(causal_repeat=True)
    trace = [(f"validate(id='INV-{i:04d}')", f"INV-{i:04d}: ok, {i * 13} EUR")
             for i in range(20)]
    assert d.run(trace) is None


def test_a_declared_poller_is_still_exempt():
    """idempotent wins: the deployer said this repetition is meaningless, and
    that declaration must survive a signal that would otherwise fire on it."""
    d = _detector(causal_repeat=True)
    trace = [("check_build_status()", "still running")] * 20
    assert d.run(trace, idempotent_tools={"check_build_status"}) is None
    assert d.run(trace) is not None, "and without the declaration it does fire"


# -- through the shipped path ----------------------------------------------


def test_the_breaker_shares_the_detectors_cache():
    """Two caches that could disagree would be worse than none."""
    encoder = CountingEncoder()
    calibrator = Calibrator()
    detector = Detector(
        encoder=encoder, calibrator=calibrator,
        config=PlateauConfig(causal_repeat=True),
    )
    breaker = Breaker(
        encoder=encoder, classify=detector.classify, calibrator=calibrator,
        enforce=True,
    )
    breaker.observe("vault_get(path='a')", "denied")
    breaker.observe("vault_get(path='a')", "denied")
    assert detector._outcome_cache == {"vault_get(path='a')": "denied"}


def test_a_classifier_without_the_hook_is_tolerated():
    """Test stubs and ablations have no note_outcome; they must not crash."""
    from plateau_breaker.detector import Quadrant, Reading

    def stub(action_sim, obs_novelty, calibrator, idempotent=False,
             causal_repeat=False):
        return Reading(action_sim, obs_novelty, quadrant=Quadrant.EXPLORE)

    breaker = Breaker(encoder=CountingEncoder(), classify=stub)
    assert breaker.observe("a()", "b").allowed is True
