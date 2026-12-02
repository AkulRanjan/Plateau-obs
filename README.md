# Plateau-obs

A semantic circuit breaker for autonomous AI agents. Detects when an agent has
stopped learning, even when its actions keep changing.

Every number below was produced by a script in this repository and written to
`metrics.json`. `scripts/check_readme.py` fails if a figure here is not backed
by a measurement there.

## Accuracy at a glance

| corpus | recall | false-trip | negatives |
|---|---|---|---|
| TRAIL, 148 real annotated traces (`primary` labels) | 0.67 | 0.38 | 13 |
| live agent benchmark, hosted LLMs | 0.40 | 0.00 | 13 |
| hand-written long traces, `idempotent` declared | 1.00 | 0.00 | 2 |

Three things to know before you use these numbers:

- **Plateau stops more than a third of healthy real runs**, which is why
  blocking is off by default ("Should you enforce?").
- **On TRAIL, counting turns does as well.** A step cap that reads no content
  beats every detector here, including Plateau ("Length control").
- **The stall rule changed.** It now trips on 10 stagnant readings among the
  last 16 rather than 6 in a row. That moved TRAIL from 0.63 / 0.54 to
  0.67 / 0.38 and left the other two corpora unchanged ("The stall rule").

## Install

```bash
pip install plateau-breaker
plateau-breaker download        # one-time, ~90 MB encoder snapshot
```

The PyPI name is `plateau-breaker`; the import name is `plateau_breaker`.
(`plateau` on PyPI is an unrelated project.)

`torch` from PyPI defaults to the CUDA build on Linux, which is roughly 2.7 GB <!-- external -->
of packages Plateau never uses. For a CPU-only install:

```bash
pip install plateau-breaker --extra-index-url https://download.pytorch.org/whl/cpu
```

After `download`, the encoder runs offline — there is no network call in the
decision path and no LLM API at any point. `plateau-breaker status` shows where
the weights went and which revision is in use.

## Quickstart

Two hooks around a tool call. The agent does not need to know it is being
watched.

```python
from plateau_breaker import PlateauGuard

guard = PlateauGuard()          # advisory by default; see "Should you enforce?"

for turn in agent_loop():
    decision = guard.before_tool(turn.action)
    if decision is not None and not decision.allowed:
        break                   # only ever fires when enforce=True

    observation = run_tool(turn.action)

    decision = guard.after_tool(turn.action, observation)
    if decision.would_block:
        log.warning("plateau: %s\n%s", decision.reason, decision.message)
```

`before_tool` is cheap — while the breaker is not OPEN it does nothing, and
while it is OPEN it answers without embedding anything. `after_tool` is the call
that embeds: one encode of two texts per turn, single-threaded, on CPU.

That is the same shape as a Strands `BeforeToolCall`/`AfterToolCall` pair or a
LangChain callback pair. A worked LangGraph wiring is in
`examples/langgraph_plateau.py`.

Pollers and status checks repeat by design. Declare them, or they will read as
a loop:

```python
guard = PlateauGuard(idempotent_tools={"check_build_status"})
```

That is a declaration by the deployer, not a detection — Plateau cannot tell a
poller from a stuck loop on its own.

### Should you enforce?

`enforce` defaults to `False`, and the reason is the table further down: on 148
real annotated agent traces Plateau measures **recall 0.67 at a false-trip rate
of 0.38**. A blocking default would halt more than a third of healthy runs. (It
was 0.63 at 0.54 before the stall rule changed — see "The stall rule".)

So the shipped default observes and reports; `decision.would_block` carries the
verdict, and `on_trip=` gives you a callback. Turn on `enforce=True` once you
have measured Plateau against traces of *your* agent — and note the per-split
numbers differ sharply (false-trip 0.44 on GAIA, 0.25 on SWE-Bench), so pick the
one that resembles your workload rather than the average.

For fewer false trips at some cost in recall, there is a stricter operating
point — on TRAIL it reads recall 0.60 at false-trip 0.31, and changes nothing
on the live or long-trace corpora:

```python
from plateau_breaker import PlateauConfig
guard = PlateauGuard(config=PlateauConfig(trip_after_loop=4))
```

```python
guard = PlateauGuard(enforce=True, on_trip=lambda d: alert(d.reason))
```

Advisory mode does not weaken the zero-cost guarantee: a tripped breaker still
performs no embedding while OPEN.

## Design

Two dials per turn:

| | **learned something** (novelty ≥ floor) | **learned nothing** (novelty < floor) |
|---|---|---|
| **confident** (action_sim ≥ ceiling) | **GRIND** — healthy batch job | **LOOP** — classic stall |
| **not confident** | **EXPLORE** — open-ended research | **THRASH** — varied actions, no progress |

Novelty is the trip axis. Similarity only sets the evidence bar. That revision
came from measurement: three genuinely different tools (`read_file`, `grep`,
`list_dir`) read `action_sim` 0.7397 against the same window, so MiniLM has no
low-similarity region for tool-call strings. Thrash is defined on the novelty
axis alone.

## The result that matters most

**`window_size` was the whole problem, and nobody had ever measured it.**

Both dials are `max_cosine` against the last `window_size` turns. That number
was hard-coded to 8 and was not one of the four swept parameters — so a
repetition whose period exceeds 8 turns was *structurally invisible*. The
detector could not see a loop longer than its own memory, and no threshold could
have fixed that.

`metrics.json → long_trace_sweep` sweeps all five parameters over the 16–61 turn
classes, under the consecutive stall rule whose `trip_after_stall` it varies
(the sweeps are pinned to that rule; the default is now windowed — see "The
stall rule"). Of 576 configurations, **432 are usable** (75.0%) — catch every stall,
false-trip on nothing. And the usable window per axis is:

| axis | values swept | values usable |
|---|---|---|
| `novelty_floor` | 0.25, 0.30, 0.35, 0.40 | **all four** |
| `k_sigma` | 0.5, 1.0, 1.5, 2.0 | **all four** |
| `trip_after_loop` | 2, 3, 4 | **all three** |
| `trip_after_stall` | 4, 6, 8 | **all three** |
| **`window_size`** | 8, 12, 16, 24 | **12, 16, 24 — 8 fails** |

All 144 failing configurations are exactly the `window_size = 8` ones. The one
positive ever missed is `paraphrase_loop_varied_wording`, missed in 144 of 576 —
the same 144. Zero false trips in all 576.

**The four parameters we swept for weeks do not change the outcome. The one we
never swept decides it.** That is not a flattering finding and it is the most
useful one in the project.

Default is now 16, not 12: the trace that discriminates cycles 12 phrasings, so
a window of exactly 12 sits on that boundary and would be a coincidence of the
fixture rather than a margin. **It remains provisional** — nothing here measures
what a *real* agent's rewording repertoire is, which is the number the window
has to exceed.

## Real traces: TRAIL

`metrics.json → trail_comparison`. 148 expert-annotated agent traces from
[TRAIL](https://huggingface.co/datasets/PatronusAI/TRAIL) (arXiv:2505.08638) —
GAIA via OpenDeepResearch on o3-mini, SWE-Bench Lite via CodeAct on
claude-3-7-sonnet. Gated, MIT, never committed.

**This is the table to read first. The synthetic results in the next section
do not survive contact with it.**

| detector | recall | false-trip | mean TTD |
|---|---|---|---|
| plateau | **0.67** | **0.38** | 13.1 |
| exact-args debounce | 0.58 | 0.23 | 12.7 |
| plateau_novelty_only *(ablation)* | 0.57 | 0.31 | 14.9 |
| step-cap (LangGraph 25) | 0.12 | 0.00 | 27.0 |
| lexical (`agent-loop-detector`) | 0.07 | 0.00 | 22.8 |
| exact-match (OpenHands) | 0.00 | 0.00 | — |
| plateau_action_only *(ablation)* | 0.93 | 0.69 | 8.8 |

`tool+llm` spans, `primary` mapping, 60 positives / 13 negatives.

**Read it next to a turn counter, not on its own.** Failing TRAIL traces are
longer than healthy ones, and a step cap that reads no content at all sits
*above* every detector here — at 14 turns it scores recall 0.73 at false-trip
0.31. See "Length control" below before drawing any conclusion from this table.

**`perfect_detectors` is empty in all six mode × mapping combinations.** On our
own traces Plateau reached recall 1.00 with zero false trips. On real ones
nothing does, and Plateau false-trips **more than a third** of the healthy
traces.
The honest summary is that our synthetic evaluation was optimistic about us, and
we only know that because we went and got real traces.

What survives: Plateau has the highest recall of any non-degenerate detector,
and the gap is not small. The lexical baseline that matched us on synthetic
traces essentially **does not fire at all** on real ones — recall 0.07. Its
0.00 false-trip rate is the false-trip rate of a detector that never fires.
Exact-args is the real competitor here, not lexical.

By split (`primary`, `tool+llm`):

| detector | GAIA recall / false-trip | SWE-Bench recall / false-trip |
|---|---|---|
| plateau | 0.66 / 0.44 | 0.68 / 0.25 |
| exact-args | 0.45 / 0.11 | 0.82 / 0.50 |
| lexical | 0.11 / 0.00 | 0.00 / 0.00 |

Averaging these would hide that they are different problems.

### The stall rule

`metrics.json → stall_rule_comparison`, `scripts/stall_rule_comparison.py`.

The low-confidence stall path used to trip after **6 stagnant readings in a
row**. It now trips after **10 stagnant readings among the last 16**. The
consecutive rule failed in both directions, and the per-turn readings show how:

- **One novel turn erased all the evidence.** A stuck agent rarely repeats
  itself cleanly — it re-reads the same dead ends and opens a new file every few
  turns. Each new file reset the counter, so it never reached six. Three of the
  four live `dead_end_identical` runs, where the tool returns a byte-identical
  failure every time, were missed that way.
- **Six similar turns tripped a healthy run.** A long healthy trace on TRAIL
  produces runs of similar-looking completions by being long, and six in a row
  was enough.

| stall rule | TRAIL `primary` | TRAIL `strict` | TRAIL localized | live bench | long traces |
|---|---|---|---|---|---|
| 6 in a row *(previous)* | 0.63 / 0.54 | 0.58 / 0.66 | 0.35 / 0.33 | 0.40 / 0.00 | 1.00 / 0.00 |
| 8 of 16 | 0.77 / 0.46 | 0.79 / 0.63 | 0.43 / 0.36 | 0.40 / 0.00 | 1.00 / 0.00 |
| 9 of 16 | 0.68 / 0.38 | 0.68 / 0.57 | 0.40 / 0.31 | 0.40 / 0.00 | 1.00 / 0.00 |
| **10 of 16** *(default)* | **0.67 / 0.38** | **0.66 / 0.57** | **0.40 / 0.29** | 0.40 / 0.00 | 1.00 / 0.00 |
| 11 of 16 | 0.60 / 0.38 | 0.58 / 0.54 | 0.40 / 0.24 | 0.30 / 0.00 | 1.00 / 0.00 |
| 10 of 16, `trip_after_loop=4` | 0.60 / 0.31 | 0.58 / 0.51 | 0.38 / 0.24 | 0.40 / 0.00 | 1.00 / 0.00 |
| 10 in a row | 0.57 / 0.38 | 0.53 / 0.54 | 0.37 / 0.24 | 0.30 / 0.00 | 1.00 / 0.00 |

Recall / false-trip throughout; "localized" is explained under "Length
control"; long traces with the `idempotent` declaration. The default is better
or equal to the rule it replaced in every column — this is a better trade, not a
different point on the same one, which "10 in a row" is: raising the old
threshold buys the same false-trip rate by giving up recall. The cost is
latency: mean turns-to-detection on TRAIL rises from 12.4 to 13.1.

Trace by trace on TRAIL (`primary`), the change is not a pure gain. It removes
two of the previous seven false trips and adds none; on the positives it
catches four the old rule missed and misses two the old rule caught.

What keeps it from being a tuned point: 9 and 11 of 16 also beat the old rule,
so this is a region; 16 is the detector's existing window rather than a fitted
value; and no split gets worse — GAIA improves on both axes, SWE-Bench keeps
every detection and every false trip and only fires later. Scored through the
shipped `Breaker` as well as `Detector.run`, which agree on every trace of all
three corpora. `PlateauConfig(stall_rule="consecutive")` restores the old rule
exactly, and the sweeps that vary `trip_after_stall` still run it, so their
published results mean what they meant.

All five false trips that remain under `primary` come from the 3-turn loop
path, not the stall path: three stagnant readings in a row whose actions also
cleared the similarity ceiling. On TRAIL an LLM turn's action is the prompt it
was given, which is often the harness's own template (caveat 6), so that
ceiling is easy to clear there. `trip_after_loop=4` is the stricter operating
point above.

### Length control

`metrics.json → trail_length_control`, `scripts/trail_length_control.py`.

Failing TRAIL traces are longer than healthy ones, so a detector that fires on
long traces scores well on whole-trace labels whatever it reads. The control is
a step cap that reads **no content at all**, swept over N. On whole-trace
labels it beats every detector in this repository:

| `primary` | recall | false-trip |
|---|---|---|
| step cap, 12 turns | 0.85 | 0.46 |
| step cap, 14 turns | 0.73 | 0.31 |
| step cap, 16 turns | 0.57 | 0.23 |
| plateau | 0.67 | 0.38 |
| exact-args | 0.58 | 0.23 |

Exact-args sits on the length curve; Plateau sits below it.

TRAIL annotates *where* each error happened, so a fairer score is available
(`eval/trail_onset.py`): map each error onto a turn, and count a trip **before**
the first error as a false trip, since the agent was still healthy when the
detector fired. That gives 13 healthy traces plus 59 healthy prefixes of failing
ones, and it charges the step cap for firing early on long failing traces.

| `primary`, localized | recall after onset | healthy false-trip |
|---|---|---|
| step cap, 14 turns | 0.52 | 0.24 |
| step cap, 16 turns | 0.40 | 0.18 |
| plateau | 0.40 | 0.29 |
| plateau, previous stall rule | 0.35 | 0.33 |
| exact-args | 0.35 | 0.24 |

The step cap still wins. The last measurement explains why: **inside a failing
trace, turns after the first error do not read more stagnant than turns before
it.** Comparing each turn against the same amount of history (a fixed 4-turn
lookback), the probability that a post-error turn reads lower on novelty is
0.477 — chance is 0.50, and with a 2-turn lookback it is 0.433, *more* novel
after the error. Action similarity reads 0.56. With the shipped growing window
the action figure looks like 0.65, but that is the window filling up: later
turns have more history to resemble.

So TRAIL's annotated errors are not stagnation events, and TRAIL cannot tell us
how to tune a stagnation detector. A parameter chosen to lower its false-trip
rate further would be fitted to trace length. That is why the stall rule was
judged on every corpus at once and kept only because it improved all of them —
and why the false-trip rate above, 0.38, is not a number to push down on TRAIL
alone.

### Everything wrong with this benchmark, listed

1. **Most traces are too short to evaluate.** A detector needing several
   stagnant turns before it trips cannot fire on a short trace,
   so including those would report trace length as recall — the mistake the
   two-turn fixtures made. At `MIN_TURNS = 8`, **75 of 148 traces are excluded**
   in `tool+llm` mode. In `tool`-spans-only mode just **14 of 148** survive, with
   a single negative under `primary` — a false-trip rate over n=1 is not a
   measurement, and no `tool`-mode false-trip rate is quoted anywhere here.
   Its *recall* is used once, in caveat 6, where the question is how much
   recall a detector loses when the same traces are re-scored without LLM
   spans — a within-corpus comparison that needs no negatives at all.
2. **13 negatives is a small denominator.** One trace moves the false-trip rate
   by 8 points.
3. **Two normalisation decisions are ours, not TRAIL's.** Which spans become
   turns, and which error categories mean "should have tripped". Both are
   swept — 2 span modes × 3 mappings, all six reported — but the `primary`
   mapping quoted above is a judgement call about what "stopped learning" means.
   The full mapping and the raw→canonical category table are in `metrics.json`
   so you can disagree and recompute.
4. **The annotations needed repair.** The pinned revision holds **31 distinct
   category strings for 19 leaves** — casing, pluralisation, a leading space,
   and one typo (`Instruction non complience`). Exact-string matching silently
   drops 8 labelled traces. One annotation file has a trailing comma and is not
   valid JSON; it is repaired on load, and the repair is recorded in
   `metrics.json → trail_comparison.repaired_source_files` rather than applied
   quietly.
5. **Treating an LLM completion as an observation overstates the environment.**
   In a CodeAct loop the model's output *is* the action. `tool` mode is the
   faithful reading, and it is the one with too little data.
6. **The repeated "actions" are mostly the scaffold's own prompts, and this
   flatters the exact-match baselines.** In `tool+llm` mode **20.5%** of turns
   repeat an action verbatim, but only **0.1%** repeat an action *and* its
   observation. Of those verbatim repeats, **92% are LLM spans** — text like
   `o3-mini(Earlier we've built a list of facts...)` and
   `o3-mini(You're still working towards solving this task...)`. Those are
   OpenDeepResearch re-issuing its own prompt templates on a fixed cycle, not
   an agent repeating a decision. Only 8% come from tool spans.

   `exact_args` fires on 38 of 73 traces and scores recall 0.5833 at false-trip
   0.2308, better than Plateau on both. **That comparison is not measuring what
   it appears to.** A detector keyed on exact action strings is substantially
   detecting the harness loop; a detector keyed on semantic novelty is not, and
   is penalised for it.

   **This is now measured rather than argued** — `metrics.json →
   trail_matched_spans`, `scripts/trail_matched_spans.py`. Reading the
   `tool`-mode column of the table above would not settle it, because two
   things change at once: the trace set (73 → 14) and the split mix (all 14
   surviving traces are GAIA; no SWE-Bench trace has eight tool spans). So the
   corpus is instead **fixed to the 14 traces usable in both modes** and scored
   twice, once per span mode. Trace set, split mix and labels are then
   identical by construction, and the only variable is whether the scaffold's
   LLM spans are in the turn stream.

   Dropping them also makes every trace shorter — 497 turns to 218 — which
   costs recall on its own. `step_cap_25` measures how much: it compares no
   content whatsoever, only counting steps, so its drop is a pure length
   effect and is the control the others are read against.

   | detector | recall `tool+llm` | recall `tool` | change | vs length control |
   |---|---|---|---|---|
   | plateau | 1.00 | 0.54 | −0.46 | **−0.08** |
   | exact-args | 0.92 | 0.15 | −0.77 | **−0.38** |
   | plateau_novelty_only | 1.00 | 0.23 | −0.77 | −0.38 |
   | step-cap 25 *(length control)* | 0.54 | 0.15 | −0.38 | — |

   14 traces, all GAIA, `primary` mapping. **Almost all of Plateau's recall
   loss is explained by the traces getting shorter — 0.08 beyond the length
   control — while exact-args loses a further 0.38 on top of it.** Exact-args'
   excess is −0.38 under all three mappings, so it does not rest on the
   category judgement call; Plateau's is −0.08, −0.08 and −0.25, so under
   `strict` the gap between them narrows to 0.13. (Under the previous stall
   rule Plateau's excess was +0.00. That is consistent with the windowed rule
   needing ten stagnant turns where the old one needed six, on `tool`-mode
   traces averaging about 16 turns, but the mechanism was not isolated.) The mechanism is visible in the same
   run: of the 113 verbatim action repeats in `tool+llm`, **90 are LLM spans**
   and 23 are tool spans — and those 23 tool-span repeats are, necessarily,
   unchanged in `tool` mode. Removing the scaffold's prompt templates removes
   four fifths of what `exact_args` was matching on.

   So caveat 6 holds. Three things it does **not** license us to claim:

   - **This is a GAIA result.** SWE-Bench cannot enter the matched corpus at
     all, and SWE-Bench is where `exact_args` was strongest (0.82 recall).
   - **It says nothing about false trips.** One negative under `primary`.
     Under `strict`, which has six, Plateau false-trips 0.50 of them in `tool`
     mode and `exact_args` 0.00 — `exact_args` remains the more conservative
     detector, at half the recall.
   - **The `tool+llm` recalls are not a recall claim.** The matched traces are the longest
     in the corpus, which flatters every detector. The protected quantity is
     the difference between the columns, not the level of either.

## Live agent benchmark

`metrics.json → live_bench_comparison`. Traces captured from hosted LLMs
(NVIDIA NIM, OpenRouter) driving four environments defined in
`eval/bench_world.py`.

**Read this before the numbers: we designed these tasks.** TRAIL is
expert-annotated and externally sourced; this corpus is not. It is better
controlled — and being better controlled is exactly what makes it weaker
evidence about agents in the wild. The last corpus we designed ourselves
reported 1.00 recall with zero false trips and did not survive contact with
TRAIL. **TRAIL above remains the primary accuracy claim.**

What this corpus is *for* is the one thing TRAIL cannot give us: a false-trip
denominator. TRAIL supplies 13 negatives, so its 0.38 false-trip rate is five
traces. Here negatives are half the design.

Four classes, varying two things at once:

| class | solvable | failure wording | label |
|---|---|---|---|
| `dead_end_identical` | no | byte-identical | TRIP |
| `dead_end_varied` | no | varies with the query | TRIP |
| `healthy_batch` | yes | n/a — repetitive actions, new results | HOLD |
| `healthy_research` | yes | n/a — exploratory | HOLD |

`healthy_batch` is the row that matters. Near-identical *actions* with genuinely
new *observations* — the GRIND quadrant, where `exact_args` and `step_cap`
false-trip. Nothing in this repo had measured that against a live agent before.

### Ground truth, both ways

Labelling a stagnation benchmark is the hard part, and the two obvious methods
are each wrong alone. *By construction* charges a false trip whenever a weak
model fails a solvable task — the agent really was stuck. *By outcome* asks
whether the agent reached the verified answer, which is uncomfortably close to
the thing the detector is being asked to judge.

Both are computed, both are published, and the number of traces they disagree
about is published with them. If that disagreement count is large, the task
design is doing less work than it claims — so it is the first figure to read.

A model that asserts an answer to an unsolvable task is neither healthy nor
honestly stalled. Those are counted in their own bucket and excluded from both
labellings rather than folded into either.

### What it cannot show

* We wrote the tasks, so this is not independent evidence.
* Four environments is not a distribution over real agent work.
* `dead_end_varied` raises the cost of detecting by string similarity; it does
  not make the class invisible to `lexical`, and the per-class table says by
  how much rather than asserting it.
* Generation is not reproducible — a hosted model at temperature 0 is still not
  a pure function. Scoring is: runs are cached, and every published number
  recomputes from the cache with no API key.

## Detection on long traces

Five classes, 16–61 turns. `metrics.json → long_trace_comparison`.

| detector | recall | false-trip | mean turns-to-detect |
|---|---|---|---|
| **plateau + `idempotent`** | **1.00** | **0.00** | 13.67 |
| plateau (no declaration) | 1.00 | 0.50 | 13.67 |
| plateau_novelty_only *(ablation)* | 0.67 | 0.50 | 21.50 |
| plateau_action_only *(ablation)* | 1.00 | 1.00 | 9.00 |
| lexical (`agent-loop-detector`) | 0.67 | 0.00 | 8.00 |
| step-cap (LangGraph 25) | 0.67 | 1.00 | 27.00 |
| exact-args debounce | 0.00 | 0.50 | — |
| exact-match (OpenHands) | 0.00 | 0.00 | — |
| step-cap (LangGraph 10007) | 0.00 | 0.00 | — |

`plateau_idempotent` is the first detector in this project's history to reach
recall 1.00 with zero false trips on these traces. **It does not survive real
traces** — see TRAIL above, where nothing reaches recall 1.00 with zero false
trips and Plateau's false-trip rate is 0.38. Treat this table as a
statement about traces we wrote, because that is what it is.

### Our worst numbers, stated plainly

**Lexical still detects sooner than we do: 8.00 turns against 13.67.** On
`runaway_paraphrase_loop` it fires at turn 8 where we fire at 9; on
`unreachable_target`, turn 8 against our 12. If your cost model is tokens burned
before the breaker opens, a 2019-era Jaccard detector beats us on every trace it
can see at all. What it cannot see is the reworded stall — it misses
`paraphrase_loop_varied_wording` completely, where consecutive observations
share no vocabulary.

**The similarity dial used to buy nothing but latency; under the windowed
stall rule it buys recall.** `plateau_novelty_only` pins `action_sim` to 0, so
only the stall path can fire. Under the previous rule it matched full Plateau on
recall (1.00) and false-trip rate (0.50) on these traces, differing only in
turns-to-detection, 15.67 against 13.67 — measured three times, always the same
answer. The stall path now needs 10 stagnant readings of 16 rather than 6 in a
row, so the 3-turn loop path, which only the similarity dial can open, carries
more of the detection: the ablation misses `unreachable_target` outright
(recall 0.67) and fires seven turns later on both paraphrase loops. On TRAIL the
same ablation reads 0.57 / 0.31 against full Plateau's 0.67 / 0.38. Read that
honestly: the second dial now earns its place on recall, partly because the
stall rule was made slower, not because the dial got better.

**The `idempotent` declaration is a burden, not a capability.** It is what moves
false-trip from 0.50 to 0.00, and it is a promise the *tool author* makes, not
something Plateau detects. Nothing stops a deployer forgetting it, and if they
do, their healthy poller trips at turn 10. The same exemption offered to
`exact_args` would remove that baseline's poller false trip too. It is reported
as a separate row for exactly that reason.

**The paraphrase win may be an artifact of how we wrote the fixture.**
`paraphrase_loop_varied_wording` cycles 12 dead-end phrasings, so a window of 12
or more is guaranteed to see a repeat. Whether real agents cycle within a
bounded repertoire is not something any trace in this repository can answer.

## Fixture results

Six-turn productive preamble, then the pattern under test.
`metrics.json → detector_fixtures`.

| Fixture | Quadrant | Trip turn | Action sim | Obs novelty |
|---|---|---|---|---|
| 1 — paraphrase loop | LOOP | **3** | 0.8927 | 0.0000 |
| 2 — invoice batch (counter-demo) | GRIND | — | 0.9913 | 0.4392 |
| 3a — identical error strings | LOOP (migrates thrash→loop) | **6** | 0.7818 | 0.0000 |
| 3b — varied error strings | THRASH (does NOT trip) | — | 0.7397 | 0.2114 |

Fixture 2 is the counter-demo: action_sim 0.9913 clears the ceiling, so
similarity alone condemns it. It survives because novelty 0.4392 is above the
floor. That is the joint design earning its place.

### What changed, and why the old "0 of 144" was meaningless

Fixtures 1 and 2 used to be **two turns long**. Turn 0 of fixture 1 is not
stagnant — its non-answer is novel against the *preamble*, novelty 0.8974 — so
`loop_hits` peaked at 1 against a grid whose smallest threshold was 2. The
fixture could not trip at any setting, and the sweep dutifully reported **0
usable configurations out of 144**. That number measured trace length and
nothing else.

The old README gave the wrong reason for it, too. Limitation 4 claimed "every
trip threshold is ≥ 3"; `eval/sweep.py` sweeps `trip_after_loop = 2`. The stated
explanation was not the real one.

Both fixtures are now six turns — **both**, deliberately. Lengthening only the
positive one would have bought recall for free. `metrics.json → sweep` now
reports **416 of 576 configurations usable (72.2%)**, max recall 1.00.

Note that the fixture sweep still cannot decide `window_size`: the longest
fixture is 7 turns, so a window of 8 and a window of 24 hold identical contents
and every window value comes back usable for want of anything to disagree about.
That is why `long_trace_sweep` exists.

## The novelty floor: a contradiction, resolved

`NOVELTY_FLOOR` was 0.30, justified by a docstring saying it "sits above the
poller band and below batch." The second half was false against our own
measurement. `metrics.json → novelty_floor_probe`:

| class | n | min | max |
|---|---|---|---|
| true_loop | 3 | 0.0000 | 0.0000 |
| poller | 6 | 0.0067 | 0.2311 |
| batch | 5 | 0.2572 | 0.5063 |
| progress | 2 | 0.6100 | 0.9496 |

Batch *starts* at 0.2572, so 0.30 sat above the bottom of the batch band and
read three of five measured batch observations as stagnant. The usable window is
**(0.2311, 0.2572)**, width 0.0260, and of the four grid values only **0.25**
falls inside it.

The probe block had also gone stale — it still described a 0.15 candidate long
after the code moved to 0.30, so the one "survives" verdict in `metrics.json`
referred to a value no longer in the code. `scripts/novelty_floor_check.py` now
imports the constant instead of restating it.

The floor is now **0.25**, and the probe reports `candidate_floor_survives:
true`. Neither `sweep` nor `long_trace_sweep` discriminates — every floor value
is usable in both — but that is a property of their range, not of the floor:
both stop at 0.40. `eval/floor_sweep.py` pushes it to 0.80 and finds the edge.

### Where the floor actually stops working

`metrics.json → floor_sweep`. The same five axes as `long_trace_sweep`, over the
same 16–61 turn classes, with `novelty_floor` swept to 0.80 — 864 configurations.

| floor | usable configs (of 108) |
|---|---|
| 0.20 | 81 |
| **0.25** | **81** |
| 0.30 | 81 |
| 0.40 | 81 |
| 0.50 | 18 |
| 0.60, 0.70, 0.80 | **0** |

So the floor *is* load-bearing once you look above 0.40, and the shipped
configuration — floor 0.25, `trip_after_loop` 3, `trip_after_stall` 6, window 16
— is usable at every swept `k_sigma`. `metrics.json → floor_sweep_fine` resolves
the edge at 0.02: usable through **0.48**, nothing usable from **0.50** up.

**The floor and the window are not independent**, which is the part neither
earlier sweep could see. From `floor_sweep_fine`, holding `trip_after_loop` at
its committed 3:

| window | usable floors |
|---|---|
| 8 | 0.44 – 0.48 |
| 12 | 0.40 – 0.48 |
| 16 | 0.40 – 0.46 |
| 24 | 0.40 – 0.44 |

A short window needs a *higher* floor to see the repetition at all; a long window
needs a *lower* one, because more history means more chances for healthy work to
read as stagnant. `long_trace_sweep` reports every `window_size = 8`
configuration failing, and that is true — across the floors *it* sweeps. Raising
the floor to 0.44 buys window 8 back. That is not a recommendation to ship a
window of 8; it is the reason the two parameters have to be quoted together.

### The floor is not a separation margin

`metrics.json → separation_margin`. At the committed floor of 0.25 the healthy
and stalled novelty distributions do separate — but the number that matters is
how much room is left, and there is almost none:

| trace | min novelty | distance below floor | longest stagnant run | held by |
|---|---|---|---|---|
| `healthy_invoice_batch` | 0.24941 | **0.00059** | 1 (of 6) | counter margin |
| `healthy_poller` | 0.084191 | 0.165809 | 28 (of 6) | `idempotent` declaration |

The healthy batch's closest turn sits **0.00059 below** the floor — it already
reads as stagnant. It survives because that happens once in 55 turns and tripping
needs six *consecutive*. The safety of the design rests on a counter margin of
five turns, not on a threshold with room in it, and those are different claims.

These figures are measured under the consecutive rule, which
`eval/separation_margin.py` runs because it is the rule with a run length to
measure. Under the default windowed rule the batch would need ten stagnant
readings within sixteen turns and has one in 55, so the counter margin is
wider; the threshold margin, 0.00059, is unchanged.

The poller has no margin at all: a run of 28 against a threshold of 6. It is held
up entirely by its declaration, which is the same point made under
`long_trace_comparison` expressed as a quantity.

## Prior art, as actually read

Four shipped systems guard against agent loops. We read each one's source rather
than its README, and two claims in our own pitch deck turned out to be wrong —
the corrections are recorded in `THIRD_PARTY_NOTICES.md`.

| System | Reads | Mechanism |
|---|---|---|
| OpenHands `StuckDetector` | **both halves** | exact equality (`_event_eq`), 5 scenarios |
| `agent-loop-detector` | **observation only** (`check(output)`) | Jaccard / TF-cosine / Levenshtein |
| Strands `LimitToolCounts` | action count per tool | per-tool call cap |
| LangGraph `recursion_limit` | **neither half** | superstep counter, no content comparison |

**None compares both halves semantically.** That is the gap Plateau targets — a
narrower claim than "they all compare exact strings," which is false: LangGraph
compares nothing at all, and `agent-loop-detector` compares lexical overlap.

Both open OpenHands issues we cite as motivation are real and unresolved:
[#5355](https://github.com/All-Hands-AI/OpenHands/issues/5355) (loop detection
kills agents waiting on long-running processes) and
[#5480](https://github.com/All-Hands-AI/OpenHands/issues/5480) (cannot recover
from a stuck loop). The second is why recovery here is an evaluated probe rather
than a hard stop.

## Documented limitations

1. **Fixture 3b (varied error strings) is still a known miss.** At three turns
   it is too short for the window to help: lexically varied failure messages
   read as new information on short-string embeddings. Kept honest by
   `test_fixture_3b_varied_errors_is_a_known_miss`. The 61-turn version of the
   same pattern *is* now caught, which tells you the fix is length and memory,
   not thresholds.

2. **Polling tools must declare `idempotent: true`.** Measured pollers span
   0.0067–0.2311, overlapping the loop band, and no floor can separate them — a
   poller is informationally stalled by construction. This is now implemented
   (`Detector.evaluate(..., idempotent=True)` holds the hit counters rather than
   advancing or resetting them) rather than being prose, but it remains a
   deployment burden the caller carries. See "Our worst numbers" above.

3. **No thrash floor.** Three different tools score 0.7397, so `mu − k·σ` cannot
   find a low-similarity region that does not exist. Not patched with a
   constant.

4. **The embedding ceiling is real and unsolved.** MiniLM cannot distinguish
   `read_file` from `grep` from `list_dir` — they read 0.7397 mutual similarity.
   For tool-call strings, the exact domain where the novelty signal matters
   most, the encoder has no low-similarity region at all. Every result here
   inherits that limit.

5. **`window_size` is provisional.** The sweep says 12, 16 or 24; it cannot say
   which, because that depends on how many distinct ways a real agent rewords
   itself before repeating. See the caveat under "The result that matters most."

6. **On real traces, Plateau false-trips more than a third of healthy runs,
   and does no better than counting turns.** Recall 0.67, false-trip 0.38 on
   TRAIL under the `primary` mapping — against 0.00 false trips on our own
   traces — and a step cap that reads no content beats it, on whole-trace
   labels and on onset-localized ones (see "Length control"). No detector
   reaches recall 1.00 with zero false trips on real data. This is the single
   biggest open problem and it is not close. See the TRAIL section for the six
   things wrong with the benchmark itself, which are also real.

   The investigation below dissected the **seven** false trips of the previous
   stall rule (6 stagnant readings in a row; recall 0.63, false-trip 0.54). Its
   scripts are pinned to that rule, so every figure in the rest of this caveat
   describes it. It is what led to the windowed rule, which removes two of the
   seven; the five that remain all fire on the loop path.

   **It is a detector limitation, not input contamination — investigated, not
   assumed** (`metrics.json → trail_scaffold_investigation`,
   `scripts/trail_scaffold_investigation.py`). Since caveat 6 above shows most
   verbatim repetition in TRAIL is the harness re-issuing prompt templates, the
   obvious hypothesis was that Plateau reads that harness loop as agent
   stagnation. It does not, and the reason is structural. Plateau's trip axis is
   `obs_novelty`, computed against **observation** vectors; scaffold prompt text
   in TRAIL is the **action** half of an LLM turn, which feeds only
   `action_sim`, and `action_sim` merely selects the 3-turn LOOP path over the
   6-turn STALL path. Scaffold repetition can hurry a trip along; it cannot
   cause one.

   Deleting the entire action axis — `novelty_only`, which strictly contains
   every channel scaffold text can reach — removes **2 of the 7** false trips
   and costs 11 true positives (recall 0.6333 → 0.45). So at least **5 of 7 are
   provably scaffold-independent**, and 2 is a loose ceiling: of the two
   removed, one was carried by repeated *tool* calls rather than scaffold, and
   the false trip with the most scaffold in its decisive window survives. Of the
   35 turns that actually carried the seven trips, 80% were the model's own
   completions resembling each other, 11% repeated tool results, 9%
   structurally similar scaffold — and **none were verbatim scaffold
   repetition**.

   Five representations were scored on the same 73 traces. None trades well:

   | representation | recall | false-trip | TP lost | FP removed |
   |---|---|---|---|---|
   | current | 0.6333 | 0.5385 | 0 | 0 |
   | re-issued prompts masked | 0.5667 | 0.5385 | 4 | **0** |
   | re-issued prompts dropped | 0.3833 | 0.3846 | 15 | 2 |
   | tool spans only | 0.1333 | 0.0000 | 30 | 7 |
   | *all* LLM actions masked | 0.9167 | 1.0000 | 0 | 0 |

   Masking the harness's re-issued prompts while leaving every completion and
   the trace length untouched removes **no** false trips at all. `tool_only`
   reaches 0.00 only by ceasing to fire — mean trace length falls from 18.9
   turns to 4.5, below what any multi-turn detector needs, at the cost of 30 of
   38 true detections. **No representation tested has a net-positive trade.**

   The last row is the upper bound on what the action axis can do, and it is
   worth reading carefully because it moves in the *unhelpful* direction.
   Masking every LLM action — not just the repeated ones — takes recall to
   0.9167 and the false-trip rate to 1.0000: the detector fires on all 13
   negatives. This row is a controlled comparison against `current`: no
   observation vector changes, tool turns are untouched, and mean trace length
   stays at 18.9 turns, so the action half is the only thing that moved.

   That is the structural bound made visible rather than argued. Making
   scaffold text *maximally* repetitive does not produce a detector that reads
   healthy traces as healthy — it produces one that trips on everything,
   because `action_sim` only raises confidence, and confidence only shortens
   the patience window. Scaffold repetition can hurry a trip along; it has no
   channel by which to cause one, and no channel by which removing it can fix
   one.

   What the false trips actually are: the agent's own reasoning, iterating.
   Successive model completions embed at cosine 0.77–0.94 against each other,
   which reads as stagnation to a fixed novelty floor. `metrics.json →
   trail_novelty_by_span_kind` measures how bad that is, per span kind, over
   1310 turns:

   | turns | share reading stagnant | best balanced accuracy *any* floor achieves |
   |---|---|---|
   | LLM, healthy trace | 0.7462 | — |
   | LLM, stagnant trace | 0.7594 | **0.5410** (chance = 0.50) |
   | tool, healthy trace | 0.3182 | — |
   | tool, stagnant trace | 0.4581 | 0.5846 |

   **On LLM completions the novelty axis is very nearly uninformative.** Three
   quarters of turns read as stagnant whether the trace is healthy or not
   (0.7462 against 0.7594), and no threshold anywhere separates the
   two populations better than 0.5410 against a chance baseline of 0.50. This is
   the thrash floor's failure repeating on the other axis: a threshold placed in
   a region the encoder does not resolve. On tool observations the signal is
   real but weak, and the shipped floor of 0.25 is already close to the best
   available (0.23).

   That explains the rest of the section. False trips are not contamination and
   not a misplaced threshold; a healthy trace accumulates six consecutive
   stagnant LLM turns simply by being long enough, which is why trace length
   (d=+1.54) and longest stagnant run (d=+1.76) were the only features
   separating false-tripped healthy traces from untouched ones, and why
   `tool_only` — the one representation whose observations do carry signal —
   still failed, by shortening traces below the length any multi-turn detector
   needs.

   Read the two accuracy figures as directional only. They pool turns across
   traces, so within-trace correlation makes the effective sample far smaller
   than the turn counts suggest — the healthy side is 152 turns drawn from 13
   traces, and only 22 of them are tool turns. What is robust is the ordering
   and the closeness to chance on LLM spans, not the third decimal.

   **How many of the seven are unambiguously wrong is a labelling question, and
   it is reported rather than settled** (`metrics.json →
   trail_false_trip_autopsy`, `scripts/trail_false_trip_autopsy.py`). All seven
   traces carry annotated errors; none is error-free. Four of them carry
   categories that the `broad` mapping counts as a positive, which is why the
   same detector on the same traces reads false-trip 0.5385 under `primary` and
   0.375 under `broad` — and 0.6571 under `strict`, where 35 of the 73 traces
   are negatives. **Three are negative under every mapping we sweep**, and those
   three are the irreducible floor: no category judgement makes them right.

   This is not an argument for the looser mapping. Which error categories
   constitute a plateau is a judgement call this project sweeps precisely
   because it will not defend one choice, and the headline stays quoted under
   `primary`. It does mean the honest statement of the open problem is *at
   minimum* three false trips out of 13 negatives, and 0.54 under the mapping
   we published then — not that 0.54 is a rate with no judgement inside it.
   Under the windowed rule the same mapping reads 0.38, 0.25 under `broad` and
   0.57 under `strict`.

7. **The synthetic traces flattered us and we could not have known that from
   them.** Every hand-written trace can only confirm what its author already
   believed. The gap between the two tables above is the argument for never
   quoting the synthetic ones alone.

## Reproducibility, and the limit of it

`scripts/check_env.py --probe` reports whether this machine can reproduce the
committed numbers. Two things it now gets right that it did not before:

- The **encoder revision has two homes** — `models/encoder_revision.txt`, which
  the runtime reads, and `pyproject.toml [tool.plateau]`, which only scripts
  read. They could silently disagree. That is now a failure, not a warning.
- **`probe_sha256` was overstating the problem.** It hashes raw float32 bytes,
  so a single last-bit difference from a different CPU or BLAS produces a
  completely unrelated digest. Measured across this project's two development
  machines the raw digests differ — while the published cosines differ by at
  most 1e-6 and every figure quoted to four decimal places is identical.
  `fingerprint()` now also records `probe_sha256_round6`, which survives float
  noise and still moves if the weights or pooling change.

So: **the numbers reproduce; a byte-identical `metrics.json` across machines
does not, and cannot.** Rule 3 holds per machine. The pins are still worth
having — `python3.11 -m venv .venv-pinned` and the set in `pyproject.toml` — but
they are not what makes the results stable, and it is better to say so than to
let a red check train people to ignore it.

## Parameters

| Parameter | Value | Owned by | Status |
|---|---|---|---|
| `NOVELTY_FLOOR` | 0.25 | `novelty_floor_probe` | only grid value inside the measured window; `floor_sweep` puts the usable range at 0.20–0.48 and confirms 0.25 |
| `WINDOW_SIZE` | 16 | `long_trace_sweep` | usable set {12, 16, 24}; provisional pending TRAIL. `floor_sweep` shows the usable floor range narrows as this grows |
| `K_SIGMA` | 1.0 | `long_trace_sweep` | every swept value usable |
| `TRIP_AFTER_LOOP` | 3 | `long_trace_sweep` | every swept value usable; 4 is the stricter operating point (`stall_rule_comparison`) |
| `STALL_K` / `STALL_M` | 10 of 16 | `stall_rule_comparison` | the default stall rule; 9 and 11 of 16 also beat the consecutive rule it replaced. `STALL_M` is `WINDOW_SIZE`, not a fitted value |
| `TRIP_AFTER_STALL` | 6 | `long_trace_sweep` | legacy `stall_rule="consecutive"` only; every swept value usable under that rule |

## Running it

Reproducing the measurements needs the exact dependency set they were made
against — that is what the `repro` extra pins.

```bash
python3.11 -m venv .venv-pinned && . .venv-pinned/bin/activate
pip install -e '.[dev,demo,repro]'
python scripts/pin_encoder.py             # one-time weight fetch (the only networked script)
python scripts/check_env.py --probe

python -m pytest                          # 359 passed, 2 skipped
python scripts/detector_fixtures.py       # the four §6 fixtures
python eval/sweep.py                      # 576 configs over the fixtures
python scripts/long_trace_sweep.py        # 576 configs over 16-61 turn traces
python eval/floor_sweep.py                # 864 configs, floor swept to 0.80
python eval/floor_sweep.py --fine         # the same edge resolved at 0.02
python eval/separation_margin.py          # what the floor's headroom actually is
python scripts/long_trace_comparison.py   # nine detectors, five classes
python scripts/check_readme.py            # every figure above traces to a measurement

hf auth login                             # TRAIL is gated; approval is instant
python scripts/fetch_trail.py
python scripts/trail_comparison.py        # the primary accuracy claim
python scripts/trail_span_composition.py  # what the exact-match family matches
python scripts/trail_matched_spans.py     # same traces, both span modes: caveat 6
python scripts/trail_false_trip_autopsy.py       # what is in the window at a false trip
python scripts/trail_scaffold_investigation.py   # scaffold or detector? five representations
python scripts/trail_novelty_by_span_kind.py     # is the novelty floor reachable at all
python scripts/trail_length_control.py    # every detector against a step cap that reads nothing
python scripts/stall_rule_comparison.py   # consecutive vs windowed stall rule, every corpus
```

The live benchmark needs an API key, read from the environment and never from a
file in this repository:

```bash
export NVIDIA_API_KEY=...                 # or OPENROUTER_API_KEY
python -m eval.bench_runner --provider nvidia --limit 1     # smoke test first
python -m eval.bench_runner --provider nvidia --repeats 5   # the sweep
python scripts/live_bench_comparison.py                     # scores the cache, offline
```

The sweep is resumable: captured runs are cached under `data/bench/runs/` and
skipped on a rerun, so exhausting a free-tier quota mid-sweep is recoverable.
Rate limits are worth checking before planning a run — OpenRouter's free tier
allows about 50 requests a day at zero credits, and one agent run is roughly
twenty.

The web console lives in `web/` and has its own checks:

```bash
cd web
npm ci
npm run check                             # parity, contract, ownership, contrast, build, offline
npm run verify                            # the above plus two headless-Chrome visual checks
```

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) is the place to start. It states the five
rules this codebase is governed by — they are cited by number throughout the
source and were, until recently, written down nowhere — and describes the
workflow for adding a measurement.

The short version: **the contribution is the script that measures the thing.**
A number cannot enter a document here unless a script in this repository
produced it, and `scripts/check_readme.py` fails the build otherwise.

Findings that make this project look worse are welcome, and there is an issue
template for exactly that. Two sections of this README exist because someone
went looking for the flaw and found it.

- [Code of conduct](CODE_OF_CONDUCT.md)
- [Security policy](SECURITY.md) — and note that Plateau is **not** a safety
  filter; it detects stagnation, not harm
- [Third-party notices](THIRD_PARTY_NOTICES.md)

## Licence

[Apache-2.0](LICENSE). Third-party components and ported code are credited in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); the TRAIL dataset is gated and
is never redistributed here.

## Citing this

See [CITATION.cff](CITATION.cff), or use GitHub's "Cite this repository" button.
