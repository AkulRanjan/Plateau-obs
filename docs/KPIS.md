# What we measure, and why

A circuit breaker is judged on four questions, in this order:

1. **Does it fire when it should?** (detection quality)
2. **Does it leave healthy work alone?** (the binding constraint)
3. **Does firing come early enough to be worth anything?** (timeliness)
4. **Does it cost less than the problem?** (overhead)

Recall alone answers none of them. It is one number in tier 1 and it is the one
most easily gamed — a detector that fires on every turn has recall 1.00.

---

## Tier 1 — detection quality

| KPI | Definition | Status |
|---|---|---|
| **recall** | detected positives / positives | reported |
| **false-trip rate** | negatives fired on / negatives | reported |
| **precision** | correct trips / all trips | **added** |
| **arming rate** | traces where the breaker ever left CALIBRATING | **added** |

**False-trip rate is the headline, not recall.** A missed stall costs tokens. A
false trip halts work that was fine, and it is the failure a user notices and
uninstalls over. On TRAIL Plateau measures 0.67 recall at 0.38 false-trip — the
second number is why `enforce` defaults to False. (Before the stall rule became
windowed it was 0.63 at 0.54.)

**Precision was missing entirely** and is the number a deployer feels: of the
interruptions you got, how many deserved to happen. Recall and false-trip cannot
be combined into it without knowing the class balance, and the class balance
differs per corpus.

**Never quote precision without the class balance next to it.** On TRAIL,
Plateau measures precision 0.89 — 89% of its trips were justified. That reads
very differently from "false-trips more than a third of all healthy runs", and both
are true of the same run. The reason is base rate: TRAIL is 60 positives to 13
negatives, **82% positive**, because it is a corpus of annotated *failures*. No
deployment looks like that. In a real agent fleet where most runs are healthy,
the same detector at the same operating point would show far worse precision,
because the negatives it false-trips on would vastly outnumber the positives it
catches.

So precision is a real KPI and a good one, and quoting it bare would be the most
flattering number in this repo. Report it as `precision 0.89 (n_pos=60,
n_neg=13)` or not at all.

**Arming rate exists because its absence hid a deadlock.** §5 only learns from
*productive* turns, so an agent that stalls early never reaches `min_samples`,
never leaves CALIBRATING, and can never trip. A detector that never arms scores
a *perfect* false-trip rate and a clean sheet everywhere except recall. Measured
on the live corpus before the fix: 4 of 23 traces never armed, and the shipped
`Breaker` caught 0 of 10 positives while `Detector.run` caught 4.

Deliberately **not** reported as a single score: no F1. F1 weights a missed
stall and a halted healthy run equally, and they are not equal. Report the pair.

## Tier 2 — timeliness

| KPI | Definition | Status |
|---|---|---|
| **turns to detection** | trip index on true positives | reported |
| **turns saved** | trace length − trip index, on true positives | **added** |
| **turns destroyed** | trace length − trip index, on false trips | **added** |
| **net turns saved** | saved − destroyed | **added** |

Recall says a stall was noticed. Turns-saved says whether noticing it was worth
anything: a detector that fires on the last turn of a 40-turn stall has perfect
recall and saves nothing. Both halves are reported because publishing only
`turns_saved` would be marketing — a false trip destroys real work, and the
signed pair is the honest form.

This is also where Plateau's actual advantage shows. On the live corpus it
detects *sooner* than `exact_args` where both fire (5 vs 7, 6 vs 7) while
scoring lower recall.

## Tier 3 — overhead

| KPI | Definition | Status |
|---|---|---|
| **encode calls per turn** | should be exactly 1 | counted, not published |
| **zero-embedding while OPEN** | invariant I2 | tested, not published |
| **wall-clock per turn** | encoder latency in the decision path | **NOT MEASURED** |

Latency has never been measured anywhere in this repo. The only cost claim is
structural — one encode of two texts per turn, single-threaded, CPU. For a guard
that sits in an agent's inner loop, "how many milliseconds does this add" is a
question a user will ask and we currently cannot answer.

## Tier 4 — recovery

| KPI | Definition | Status |
|---|---|---|
| **recovery rate** | HALF_OPEN probes that correctly reopened | **NOT MEASURED** |
| **re-trip rate** | reopened runs that stalled again | **NOT MEASURED** |

The §8 state machine has a probe-and-recover path with backoff, and no benchmark
scores it. A breaker that trips correctly but never reopens is a turn cap with
extra steps.

---

## Reporting rules

**Never average across classes or splits.** TRAIL's false-trip rate is 0.67 on
GAIA and 0.25 on SWE-Bench; the mean of those describes no workload that exists.
The same applies to the live benchmark's four classes.

**Rates are `None`, never `0.0`, when the denominator is empty.** A split with no
negatives has no false-trip rate. Reporting 0.00 there reads as a result rather
than an absence.

**A detector that never fires is not perfect.** It scores false-trip 0.00 and
precision `None`. `perfect_detectors` requires recall 1.0 *and* false-trip 0.0.

**Score the shipped path.** Every accuracy number in this repo was historically
computed from `Detector.run`, which has no state machine, no warmup gate and no
cooldown — while users run `Breaker` via `PlateauGuard`. Before the CALIBRATING
deadlock was fixed those two disagreed badly: on the live corpus `Detector.run`
caught 4 of 10 positives and `Breaker` caught **0**.

They now agree exactly — TRAIL 0.6667/0.3846, live benchmark 0.40/0.00 on every
individual trace, and all five hand-written long traces
(`metrics.json → stall_rule_comparison.shipped_path_agreement`) — so the
published figures describe both. Keep it that way: score with `eval.harness.breaker_run`
and report both whenever they differ by anything at all.

And re-measure after changing a fix. An intermediate measurement of a narrower
version of that fix read 0.4615 false-trip and was briefly reported as
validating the final code; the final code measured 0.5385. Carrying a number
forward across a change is how a wrong figure gets published. The windowed
stall rule was handled that way: every `metrics.json` entry was regenerated
after the change, and the scripts that study the old rule are pinned to it
rather than silently re-measuring the new one.
