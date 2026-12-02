"""§6 (revised) -- the trip predicate and the four quadrant labels.

Plateau reads two things per turn:

    action_sim    how much this action resembles recent actions
    obs_novelty   how much this observation differs from recent observations

**Novelty is the trip axis. Similarity only sets the evidence bar.** That is the
central revision, and it came out of measurement rather than preference: three
genuinely different tools (`read_file`, `grep`, `list_dir`) read `action_sim`
0.7397 against the same window, so MiniLM has no low-similarity region for
tool-call strings at all. A thrash floor of the form ``mu - k*sigma`` was looking
for a region that does not exist, so it is gone -- not patched with a constant.

The predicate::

    stagnant  = obs_novelty < NOVELTY_FLOOR            # the trip axis
    confident = action_sim >= calibrator.sim_ceiling    # the evidence bar

    stagnant and confident  ->  loop_hits += 1, stall_hits += 1
    stagnant only           ->  loop_hits  = 0, stall_hits += 1
    neither                 ->  loop_hits  = 0, stall_hits  = 0

    trip = loop_hits >= TRIP_AFTER_LOOP
        or (stagnant readings among the last STALL_M) >= STALL_K

An unambiguous loop -- the agent asking the same question and getting the same
non-answer -- trips in 3 turns. A stall the detector is less sure about still
trips, but needs most of its window (10 of the last 16 readings) to have
learned nothing. Low-confidence stagnation is slower to act on, which is the
right bias when the cost of a false trip is interrupting a working agent.

The stall path counts within a window rather than in a row. The consecutive
rule (``stall_hits >= 6``) let one novel turn wipe all accumulated evidence, so
an agent that wanders -- re-reading the same dead ends with an occasional new
file in between -- never tripped, while a healthy agent producing six similar
completions in a row did. ``PlateauConfig(stall_rule="consecutive")`` restores
it exactly; see that field for the measurements behind the change.

The four labels, kept because the demo and counter-demo both read them:

                       learned something          learned nothing
                       (novelty >= floor)         (novelty < floor)
    confident           GRIND                      LOOP        <- trips at 3
    (sim >= ceiling)    a batch job. healthy.      the classic stall.

    not confident       EXPLORE                    THRASH      <- trips at 6
    (sim <  ceiling)    open-ended research.       varied actions, no progress.
                        healthy.

There is no MIDDLE category. What used to fall there is now THRASH with a slower
trip, which is the honest reading: an agent that has stopped learning has stopped
learning, whether or not its actions look repetitive.

GRIND is the counter-demo. The invoice batch reads `action_sim` 0.9913, which
clears the ceiling comfortably -- so similarity alone would condemn it. It is
protected by novelty (0.4392) and nothing else. That is the joint design earning
its place, and it is pinned by
``test_batch_protected_by_novelty_not_similarity``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Collection

import numpy as np

from plateau_breaker.calibrator import NOVELTY_FLOOR, Calibrator
from plateau_breaker.encoder import max_cosine

#: Consecutive unambiguous-loop readings before the breaker trips.
#: PROVISIONAL -- sweep owns it.
TRIP_AFTER_LOOP = 3

#: Consecutive stagnant readings of any confidence before the breaker trips.
#: Used only by the legacy ``stall_rule="consecutive"``.
#: PROVISIONAL -- sweep owns it.
TRIP_AFTER_STALL = 6

#: The default stall rule: trip when at least STALL_K of the last STALL_M
#: evidence-bearing readings were stagnant. STALL_M is the detector's window,
#: so the rule reads "most of what the detector can see taught it nothing".
#: See PlateauConfig.stall_rule for the measurements.
STALL_K = 10
STALL_M = 16

#: Value `action_sim` is pinned to under the novelty_only ablation. Below
#: HARD_LO, so `confident` can never be true.
NOVELTY_ONLY_ACTION_SIM = 0.0

#: How many previous turns each dial is measured against.
#:
#: Both dials are `max_cosine` against this window, so a repetition spaced
#: further apart than `window_size` is structurally invisible: the detector
#: cannot see a loop whose period exceeds its own memory. `plateau_breaker.breaker`
#: imports this so the live breaker and the evaluated detector cannot drift.
#:
#: Was hard-coded to 8 and swept by nothing. `metrics.json ->
#: long_trace_sweep` now measures it, and it is **the only load-bearing axis of
#: the five**: 432 of 576 configurations are usable, and all 144 failures are
#: exactly the window_size=8 ones. Every value of novelty_floor, k_sigma,
#: trip_after_loop and trip_after_stall is usable. The four parameters that were
#: swept do not change the outcome; the one that was not swept decides it.
#:
#: The usable set is {12, 16, 24}. 16 is taken rather than 12 because the trace
#: that discriminates cycles 12 phrasings, so a window of exactly 12 sits on the
#: boundary and would be a coincidence of that fixture rather than a margin.
#: STILL PROVISIONAL: no measurement here says what a *real* agent's rewording
#: repertoire is, which is what this value has to exceed. See
#: metrics.json -> trail_comparison.
WINDOW_SIZE = 16


class Quadrant(str, Enum):
    """Every turn gets exactly one. There is no MIDDLE."""

    GRIND = "grind"
    LOOP = "loop"
    EXPLORE = "explore"
    THRASH = "thrash"


#: The two stagnant quadrants. Both trip; they differ only in how many
#: consecutive readings it takes.
STAGNANT_QUADRANTS = frozenset({Quadrant.LOOP, Quadrant.THRASH})


@dataclass(frozen=True)
class Reading:
    """One turn's two dials, its label, and the accumulated evidence."""

    action_sim: float
    obs_novelty: float
    quadrant: Quadrant = Quadrant.EXPLORE
    stagnant: bool = False
    confident: bool = False
    loop_hits: int = 0
    stall_hits: int = 0
    is_trip: bool = False
    turn_index: int = 0
    sim_ceiling: float = 0.0
    novelty_floor: float = NOVELTY_FLOOR
    #: Which rule fired: "loop", "stall", or "" when nothing did.
    #:
    #: The distinction is load-bearing, not bookkeeping. `stagnant` compares
    #: novelty against a **fixed** floor; `confident` compares similarity
    #: against the **calibrated** ceiling. So a stall trip carries evidence that
    #: does not depend on the calibrator having warmed up, and a loop trip does.
    #: §8 uses exactly that to decide what it may act on while CALIBRATING.
    trip_path: str = ""
    #: This action had already produced this exact observation before.
    causal_repeat: bool = False
    #: Stagnant readings among the last ``stall_m`` evidence-bearing turns --
    #: the quantity the default stall rule trips on. ``stall_hits`` stays the
    #: consecutive count, for the legacy rule and for display.
    stall_recent: int = 0


@dataclass
class PlateauConfig:
    """Detector configuration, including the two ablation switches.

    Attributes:
        novelty_floor: the fixed floor, and the calibration gate. See §5.
        trip_after_loop: consecutive unambiguous-loop readings before tripping.
        trip_after_stall: consecutive stagnant readings before tripping.
        action_only: **ablation.** Pins ``obs_novelty`` to 0.0, so every turn
            reads as stagnant and only the similarity dial carries information --
            i.e. what every shipped repetition detector already does. Its purpose
            is to *fail*: it must trip on the healthy invoice batch, and the full
            detector must not.
        novelty_only: **ablation.** Pins ``action_sim`` to 0.0, so ``confident``
            is never true and only the ``stall_hits`` path can fire. Isolates what
            the similarity dial contributes. If this matches full Plateau on
            everything except turns-to-detection, that is the honest finding and
            it belongs in the README.
    """

    novelty_floor: float = NOVELTY_FLOOR
    trip_after_loop: int = TRIP_AFTER_LOOP
    trip_after_stall: int = TRIP_AFTER_STALL
    window_size: int = WINDOW_SIZE
    action_only: bool = False
    novelty_only: bool = False
    #: **Off by default.** When on, a turn whose action has already produced
    #: this exact observation before is treated as stagnant regardless of what
    #: the encoder says.
    #:
    #: The motivating evidence: `exact_args` -- fifty lines, no embeddings --
    #: measured false-trip 0.2308 on TRAIL against Plateau's 0.5385 under the
    #: previous stall rule (0.3846 under the current one), at comparable recall. It wins on one fact Plateau discards: an action that
    #: produces an identical result is unambiguous, where cosine >= ceiling is a
    #: soft guess. This links the two halves Plateau scores separately, which is
    #: what "the environment stopped responding differently" actually means.
    #:
    #: Default off so no published number moves until it has been measured on
    #: data it was not designed against.
    causal_repeat: bool = False
    #: How the low-confidence stall path accumulates evidence.
    #:
    #: ``"window"`` (default): trip when ``stall_k`` of the last ``stall_m``
    #: evidence-bearing readings were stagnant. ``"consecutive"``: the original
    #: rule, ``trip_after_stall`` stagnant readings in a row.
    #:
    #: Changed because the consecutive rule measured as a worse trade-off on
    #: every corpus in this repo, not merely a different point on the same one.
    #: Against the consecutive default (6 in a row), 10 of 16:
    #:
    #:   TRAIL primary   recall 0.63 -> 0.67, false-trip 0.54 -> 0.38
    #:   TRAIL strict    recall 0.58 -> 0.66, false-trip 0.66 -> 0.57
    #:   live benchmark  0.40 / 0.00, unchanged
    #:   long traces     1.00 / 0.00 (idempotent), unchanged
    #:   cost            mean turns-to-detection 12.4 -> 13.1 on TRAIL
    #:
    #: GAIA improves on both axes; SWE-Bench keeps every detection and every
    #: false trip and only fires later. 9 and 11 of 16 also beat the
    #: consecutive rule, so this is a region rather than a tuned point, and
    #: stall_m is the window size rather than a fitted value.
    #:
    #: The mechanism: one novel turn reset the consecutive counter, so an
    #: agent that wanders -- re-reading the same dead ends with an occasional
    #: new file in between -- never accumulated six in a row (three of four
    #: live `dead_end_identical` runs were missed that way), while a healthy
    #: run with six similar completions back to back tripped.
    stall_rule: str = "window"
    stall_k: int = STALL_K
    stall_m: int = STALL_M

    def __post_init__(self) -> None:
        if self.action_only and self.novelty_only:
            raise ValueError(
                "action_only and novelty_only are mutually exclusive ablations"
            )
        if self.stall_rule not in ("window", "consecutive"):
            raise ValueError(
                f"stall_rule must be 'window' or 'consecutive', got {self.stall_rule!r}"
            )
        if self.stall_rule == "window" and not 1 <= self.stall_k <= self.stall_m:
            raise ValueError(
                f"need 1 <= stall_k <= stall_m, got {self.stall_k} of {self.stall_m}"
            )

    @property
    def label(self) -> str:
        if self.action_only:
            return "plateau_action_only"
        if self.novelty_only:
            return "plateau_novelty_only"
        if self.causal_repeat:
            return "plateau_causal"
        return "plateau"


def quadrant(stagnant: bool, confident: bool) -> Quadrant:
    """Label a reading from the two predicates."""
    if stagnant:
        return Quadrant.LOOP if confident else Quadrant.THRASH
    return Quadrant.GRIND if confident else Quadrant.EXPLORE


class Detector:
    """Owns the encoder, the window, the calibrator, and the hit counters.

    §6 owns the multi-turn accumulation, because the two thresholds
    (``TRIP_AFTER_LOOP`` and ``TRIP_AFTER_STALL``) apply to two different
    conditions and a single counter cannot express that. The breaker therefore
    opens on ``Reading.is_trip`` rather than counting for itself.
    """

    def __init__(
        self,
        encoder,
        calibrator: Calibrator | None = None,
        config: PlateauConfig | None = None,
        window_size: int | None = None,
    ) -> None:
        self.encoder = encoder
        self.config = config or PlateauConfig()
        self.calibrator = calibrator if calibrator is not None else Calibrator(
            novelty_floor=self.config.novelty_floor
        )
        # The config owns the window so the sweep can vary it; the kwarg stays
        # as an explicit per-instance override for callers that build a Detector
        # without a config.
        window_size = (
            self.config.window_size if window_size is None else window_size
        )
        self.window_size = window_size
        self._action_vecs: deque[np.ndarray] = deque(maxlen=window_size)
        self._obs_vecs: deque[np.ndarray] = deque(maxlen=window_size)
        self._turn_index = 0

        self.loop_hits = 0
        self.stall_hits = 0
        #: Stagnant-or-not for the last stall_m evidence-bearing readings.
        #: Idempotent turns are not appended: they carry no evidence either way.
        self._stall_history: deque[bool] = deque(maxlen=self.config.stall_m)
        self.readings: list[Reading] = []

        #: action string -> the observation it last produced. Populated only
        #: when config.causal_repeat is on. Unbounded, like `readings` and the
        #: calibrator log; a very long run grows it slowly.
        self._outcome_cache: dict[str, str] = {}

    # -- dials ----------------------------------------------------------------

    def dials(self, action_vec, obs_vec) -> tuple[float, float]:
        """Compute (action_sim, obs_novelty) against the current window.

        On the first turn the window is empty, so ``max_cosine`` returns 0.0:
        similarity 0.0 and novelty 1.0. A run starts maximally novel, which is
        correct -- nothing has been seen yet to be redundant with.
        """
        action_sim = max_cosine(action_vec, self._action_vecs)
        # Float error on an identical pair can push cosine a hair above 1.0 and
        # report novelty as -0.0000, which is noise in every log and report.
        obs_novelty = max(0.0, 1.0 - max_cosine(obs_vec, self._obs_vecs))
        return self._apply_ablation(action_sim, obs_novelty)

    def _apply_ablation(self, action_sim: float, obs_novelty: float):
        if self.config.action_only:
            # Blind to the observation half: everything reads as stagnant.
            return action_sim, 0.0
        if self.config.novelty_only:
            # Blind to the action half: `confident` can never be true.
            return NOVELTY_ONLY_ACTION_SIM, obs_novelty
        return action_sim, obs_novelty

    # -- the predicate --------------------------------------------------------

    def classify(
        self,
        action_sim: float,
        obs_novelty: float,
        calibrator: Calibrator,
        causal_repeat: bool = False,
        idempotent: bool = False,
    ) -> Reading:
        """Apply the §6 predicate and advance the hit counters.

        Called once per turn -- by :meth:`evaluate`, or by the breaker as its §6
        seam. Calling it twice for one turn would double-count.

        ``idempotent`` is the declaration the caller makes about the *tool*, not
        about this turn. A tool that legitimately returns near-identical
        observations -- a poller, a clock, a status endpoint -- is
        informationally stalled by construction, and the measured novelty
        distribution shows pollers (0.0067-0.2311) overlapping the loop band, so
        no floor can separate the two. The turn is still embedded, still
        labelled, and still enters the window; it simply carries **no evidence
        either way**, so the counters are neither advanced nor reset.

        This is a burden on the caller, not a detection. Plateau does not solve
        the poller case -- it requires the tool author to declare it.
        """
        action_sim, obs_novelty = self._apply_ablation(action_sim, obs_novelty)

        # A causal repeat is stagnation by definition: this action has already
        # produced exactly this result, so the environment has told us nothing
        # new whatever the embedding distance says. It only ever *adds*
        # stagnation, never removes it.
        stagnant = obs_novelty < self.config.novelty_floor or causal_repeat
        confident = action_sim >= calibrator.sim_ceiling

        if idempotent:
            pass  # No evidence in either direction. Hold, do not reset.
        elif stagnant and confident:
            self.loop_hits += 1
            self.stall_hits += 1
        elif stagnant:
            self.loop_hits = 0
            self.stall_hits += 1
        else:
            self.loop_hits = 0
            self.stall_hits = 0
        if not idempotent:
            self._stall_history.append(stagnant)
        stall_recent = sum(self._stall_history)

        loop_trip = self.loop_hits >= self.config.trip_after_loop
        if self.config.stall_rule == "window":
            stall_trip = stall_recent >= self.config.stall_k
        else:
            stall_trip = self.stall_hits >= self.config.trip_after_stall
        is_trip = loop_trip or stall_trip
        # A loop trip is the stronger claim (stagnant *and* confident), so it
        # wins the label when both hold.
        trip_path = "loop" if loop_trip else ("stall" if stall_trip else "")

        return Reading(
            trip_path=trip_path,
            action_sim=action_sim,
            obs_novelty=obs_novelty,
            quadrant=quadrant(stagnant, confident),
            stagnant=stagnant,
            confident=confident,
            loop_hits=self.loop_hits,
            stall_hits=self.stall_hits,
            is_trip=is_trip,
            turn_index=self._turn_index,
            sim_ceiling=calibrator.sim_ceiling,
            novelty_floor=self.config.novelty_floor,
            causal_repeat=causal_repeat,
            stall_recent=stall_recent,
        )

    def note_outcome(self, action_text: str, observation_text: str) -> bool:
        """Has this action already produced exactly this observation?

        Records the pair and answers for next time. Returns False always when
        ``config.causal_repeat`` is off, so the cache costs nothing unless asked
        for.

        Matching is normalised-exact, not fuzzy, and deliberately so. The signal
        is only worth having because it is *unambiguous* -- that is what
        `exact_args` wins on. An embedding comparison here would reintroduce
        exactly the softness this is meant to sidestep, and a second cosine call
        would break the one-encode-per-turn budget.

        Keyed on the full action string, so `read_file(path='a')` and
        `read_file(path='b')` are different actions -- unlike `exact_args`,
        which keys on tool name plus serialised args and is brittle to argument
        ordering.
        """
        if not self.config.causal_repeat:
            return False
        key = " ".join(action_text.split())
        fingerprint = " ".join(observation_text.split())
        seen = self._outcome_cache.get(key)
        self._outcome_cache[key] = fingerprint
        return seen is not None and seen == fingerprint

    def reset_hits(self) -> None:
        """Clear accumulated evidence. Called by the breaker on §8 transition 7."""
        self.loop_hits = 0
        self.stall_hits = 0
        # Recovery must clear the window too, or the stagnant readings that
        # caused the trip would re-trip the breaker on its first probe.
        self._stall_history.clear()

    # -- standalone entry point -----------------------------------------------

    def evaluate(
        self,
        action_text: str,
        observation_text: str,
        idempotent: bool = False,
    ) -> Reading:
        """Embed one turn, read both dials, label it, advance the window.

        One encoder call per turn: both halves go through in a single batch.
        """
        vecs = self.encoder.encode([action_text, observation_text])
        action_vec, obs_vec = vecs[0], vecs[1]

        action_sim, obs_novelty = self.dials(action_vec, obs_vec)
        reading = self.classify(
            action_sim,
            obs_novelty,
            self.calibrator,
            idempotent=idempotent,
            causal_repeat=self.note_outcome(action_text, observation_text),
        )

        # The gate applies here too: only informative turns teach the baseline.
        self.calibrator.update(action_sim=action_sim, obs_novelty=obs_novelty)

        self._action_vecs.append(action_vec)
        self._obs_vecs.append(obs_vec)
        self._turn_index += 1
        self.readings.append(reading)
        return reading

    def run(self, turns, idempotent_tools: Collection[str] = ()) -> int | None:
        """Evaluate a whole trace. Returns the 0-indexed trip turn, or None.

        Matches the baselines' ``detect(turns) -> int | None`` contract so the
        harness can treat Plateau and the ported detectors identically.

        ``idempotent_tools`` names the tools whose turns carry no evidence -- see
        :meth:`classify`. The tool name is the action string up to its first
        ``(``, the same convention the baseline adapter uses.
        """
        idempotent_tools = frozenset(idempotent_tools)
        for action_text, observation_text in turns:
            idempotent = action_text.split("(")[0] in idempotent_tools
            if self.evaluate(
                action_text, observation_text, idempotent=idempotent
            ).is_trip:
                return self._turn_index - 1
        return None

    # -- introspection --------------------------------------------------------

    def quadrant_counts(self) -> dict[str, int]:
        counts = {q.value: 0 for q in Quadrant}
        for reading in self.readings:
            counts[reading.quadrant.value] += 1
        return counts

    def snapshot(self) -> dict[str, object]:
        return {
            "variant": self.config.label,
            "turns": self._turn_index,
            "loop_hits": self.loop_hits,
            "stall_hits": self.stall_hits,
            "stall_recent": sum(self._stall_history),
            "quadrants": self.quadrant_counts(),
            "calibrator": self.calibrator.snapshot(),
        }
