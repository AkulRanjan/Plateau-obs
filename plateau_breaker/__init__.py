"""Plateau -- a semantic circuit breaker for autonomous AI agents.

Plateau watches progress instead of failures. It asks "is the agent still
learning anything new?" rather than "is the agent repeating itself?".

Quickstart -- two hooks around a tool call::

    from plateau_breaker import PlateauGuard

    guard = PlateauGuard()                       # advisory by default

    observation = run_tool(action)
    decision = guard.after_tool(action, observation)
    if decision.would_block:
        log.warning("plateau: %s", decision.reason)

Accuracy, stated up front: on 148 real annotated agent traces (TRAIL) Plateau
measures recall 0.67 at a false-trip rate of 0.38 -- it would stop more than
a third of healthy runs, and a plain turn counter does as well on that corpus.
That is why ``enforce`` defaults to False. Pass ``PlateauGuard(enforce=True)``
only once you have tuned it on your own traces.
See the README for the per-benchmark split, which differs sharply (GAIA 0.44
false-trip, SWE-Bench 0.25) and should never be averaged.
"""

from plateau_breaker.breaker import (
    BACKOFF,
    COOLDOWN_TURNS,
    MAX_COOLDOWN,
    TRIP_AFTER,
    Breaker,
    Classifier,
    Decision,
    State,
)
from plateau_breaker.calibrator import (
    CONSERVATIVE_DEFAULT,
    HARD_HI,
    HARD_LO,
    K_SIGMA,
    MIN_SAMPLES,
    NOVELTY_FLOOR,
    CalibrationRecord,
    Calibrator,
    clamp,
)
from plateau_breaker.detector import (
    STAGNANT_QUADRANTS,
    STALL_K,
    STALL_M,
    TRIP_AFTER_LOOP,
    TRIP_AFTER_STALL,
    WINDOW_SIZE,
    Detector,
    PlateauConfig,
    Quadrant,
    Reading,
    quadrant,
)
from plateau_breaker.encoder import (
    ENCODER_DIM,
    MODEL_ID,
    PINNED_REVISION,
    SEED,
    MiniLMEncoder,
    TurnText,
    cosine,
    default_models_dir,
    max_cosine,
    pinned_revision,
    resolved_revision,
)
from plateau_breaker.escape import EscapeCandidate, EscapeTracker
from plateau_breaker.guard import PlateauGuard

__version__ = "0.1.0"

__all__ = [
    # The integration surface most users need.
    "PlateauGuard",
    "Breaker",
    "Decision",
    "State",
    "Detector",
    "PlateauConfig",
    "Reading",
    "Quadrant",
    "Calibrator",
    "MiniLMEncoder",
    # Supporting types.
    "Classifier",
    "CalibrationRecord",
    "EscapeTracker",
    "EscapeCandidate",
    "TurnText",
    # Functions.
    "cosine",
    "max_cosine",
    "quadrant",
    "clamp",
    "pinned_revision",
    "resolved_revision",
    "default_models_dir",
    # Parameters, exported so a caller can see what the defaults are.
    "ENCODER_DIM",
    "MODEL_ID",
    "PINNED_REVISION",
    "SEED",
    "WINDOW_SIZE",
    "NOVELTY_FLOOR",
    "K_SIGMA",
    "MIN_SAMPLES",
    "TRIP_AFTER",
    "TRIP_AFTER_LOOP",
    "TRIP_AFTER_STALL",
    "STALL_K",
    "STALL_M",
    "COOLDOWN_TURNS",
    "BACKOFF",
    "MAX_COOLDOWN",
    "CONSERVATIVE_DEFAULT",
    "HARD_LO",
    "HARD_HI",
    "STAGNANT_QUADRANTS",
    "__version__",
]
