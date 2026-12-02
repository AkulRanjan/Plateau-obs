"""The two-hook integration surface.

Attaching Plateau to an existing agent is a hook, not a rewrite. Everything the
detector needs is the text of an action and the text of the observation it
produced, so the seam is a pair of callbacks around a tool call:

    guard = PlateauGuard()

    decision = guard.before_tool(action)          # cheap; usually a no-op
    if decision is not None and not decision.allowed:
        ...                                        # enforcing mode vetoed it
    observation = run_tool(action)
    decision = guard.after_tool(action, observation)   # this is what embeds
    if decision.would_block:
        log.warning("plateau: %s", decision.reason)

That is the same shape as a Strands ``BeforeToolCall``/``AfterToolCall`` pair,
a LangChain callback pair, or the two LangGraph nodes in
``examples/langgraph_plateau.py``.

This class used to live in that example. It is here because it, not
``Breaker``, is what a user actually wires up.
"""

from __future__ import annotations

from typing import Any, Callable, Collection

from plateau_breaker.breaker import Decision


class PlateauGuard:
    """Two hooks around a tool call. Framework-agnostic on purpose.

    ``before_tool`` is cheap: while the breaker is not OPEN it does nothing at
    all, and when it is OPEN it answers without embedding anything.
    ``after_tool`` is where the encoder runs, on turns that actually happened.

    Args:
        breaker: a pre-built :class:`~plateau_breaker.breaker.Breaker`. When
            omitted one is constructed with a shared encoder and calibrator --
            the sharing is load-bearing, see below.
        enforce: whether a trip stops the agent. Defaults to False (advisory);
            see :class:`~plateau_breaker.breaker.Breaker` for why.
        on_trip: called with the Decision each time the breaker opens.
        idempotent_tools: tool names whose repetition is not evidence of a loop.
        config: detector configuration, used only when ``breaker`` is omitted.
            For example ``PlateauConfig(trip_after_loop=4)`` is the stricter
            operating point: on TRAIL it trades recall 0.67 -> 0.60 for
            false-trip 0.38 -> 0.31, with the live and long-trace corpora
            unchanged.

    The default wiring shares one encoder between the detector and the breaker,
    passes one calibrator to both, and injects ``detector.classify`` as a *bound
    method* -- recovery (transition 7) reaches back through
    ``classify.__self__`` to clear §6's hit counters, so an unbound function
    would silently break recovery.
    """

    def __init__(
        self,
        breaker: Any | None = None,
        *,
        enforce: bool = False,
        on_trip: Callable[[Decision], None] | None = None,
        idempotent_tools: Collection[str] = (),
        config: Any | None = None,
    ) -> None:
        if breaker is not None and config is not None:
            raise ValueError("pass config or a pre-built breaker, not both")
        if breaker is None:
            from plateau_breaker.breaker import Breaker
            from plateau_breaker.calibrator import Calibrator
            from plateau_breaker.detector import Detector, PlateauConfig
            from plateau_breaker.encoder import MiniLMEncoder

            encoder = MiniLMEncoder().load()
            config = config if config is not None else PlateauConfig()
            calibrator = Calibrator(novelty_floor=config.novelty_floor)
            detector = Detector(encoder=encoder, calibrator=calibrator, config=config)
            breaker = Breaker(
                encoder=encoder,
                classify=detector.classify,
                calibrator=calibrator,
                enforce=enforce,
                on_trip=on_trip,
                idempotent_tools=idempotent_tools,
            )
        self.breaker = breaker

    @property
    def state(self) -> str:
        return self.breaker.state.value

    @property
    def enforcing(self) -> bool:
        return self.breaker.enforce

    def before_tool(self, action: str) -> Decision | None:
        """Ask permission. Returns None when the breaker has no opinion yet.

        Only consulted while OPEN -- that is what makes a tripped breaker free.
        In advisory mode the returned Decision is always ``allowed``; read
        ``would_block`` to see what an enforcing breaker would have done.
        """
        if self.breaker.state.value != "OPEN":
            return None
        return self.breaker.observe(action, "")

    def after_tool(self, action: str, observation: str) -> Decision:
        """Score the completed turn. This is the call that embeds."""
        return self.breaker.observe(action, observation)
