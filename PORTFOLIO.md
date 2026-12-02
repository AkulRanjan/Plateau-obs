# Portfolio copy — corrected

Drop-in replacement for the current Plateau entry. Changes from the live version
are listed at the bottom with the reason for each.

---

shipped
Jul 2026
VIT Chennai Frontier AI Hackathon — 3rd place

## Plateau

**Semantic circuit breaker for AI agents**

A detector that trips on semantic information stagnation rather than textual
repetition, so autonomous agent loops can be caught when they stop making
progress — not merely when they start repeating themselves.

| | |
|---|---|
| **Passing tests** | 198 · validation suite |
| **Real traces evaluated** | 148 · TRAIL, expert-annotated |
| **Distribution** | pip · `pip install plateau-breaker` |

### The problem

An autonomous agent that has stopped making progress will often keep producing
output that looks like progress. It rephrases its last conclusion, tries a
variation of the tool call that already failed, restates the plan in new words.
Tokens keep being spent; information stops accumulating.

The standard guard against this is repetition detection over the text. That
guard fails in both directions:

- An agent that paraphrases itself is stuck, but the strings differ, so nothing
  trips.
- An agent legitimately iterating on a structured format produces similar text
  while genuinely progressing, so the breaker trips on healthy work.

The signal people actually want is not "is it repeating words" but "is it still
learning anything."

### The approach

Plateau measures semantic stagnation. Each step's output is embedded, and
successive steps are compared in embedding space rather than as strings. When
new steps stop moving the agent to a meaningfully different position, the
breaker trips.

Two design choices carry the work:

**Offline embeddings.** Comparison runs on local sentence embeddings, not an API
call. A circuit breaker that depends on a network round trip per step adds
latency and a new failure mode to the exact loop it is supposed to protect.

**A self-calibrating baseline.** There is no universal threshold for "too
similar." What counts as normal step-to-step movement differs by task, by model,
and by prompt. So the threshold is not a constant — Plateau calibrates against
the agent's own observed baseline and trips relative to that.

### Validation, and what it showed

Testing a detector whose ground truth is fuzzy is its own problem: there is no
labelled corpus of "stuck agent loops." Validation is a 198-test suite, a live
two-machine demo run at the hackathon, and — the part that mattered — an
evaluation against 148 expert-annotated real agent traces from TRAIL.

That last one contradicted our own results. On traces we wrote, Plateau reached
perfect recall with zero false trips. On real ones it measured **recall 0.63 at
a false-trip rate of 0.54**, and no detector we tested — ours or the four
production baselines — reaches perfect scores on real data. The synthetic
evaluation had been optimistic about us.

Taking the false trips apart led to a better stall rule — trip on 10 stagnant
readings out of the last 16 instead of 6 in a row — which moves TRAIL to
**recall 0.67 at false-trip 0.38** without costing anything on the other two
corpora. It also showed the harder truth: on TRAIL a plain turn counter does
as well as any detector, because the annotated failures there are not
stagnation. Both are in the README.

A separate sweep found that of five parameters, only one — the comparison window
size — changes any outcome. The four the team had spent weeks tuning are inert
on this evidence, and the one that decided everything had never been swept.

Both findings are in the README with the measurements that produced them,
because a detector's false-trip rate is the number a user needs first.

That is also why the shipped default is **advisory**: Plateau observes and
reports, and blocking is something you opt into after measuring it against your
own agent's traces.

### Status

Built for the VIT Chennai Frontier AI Hackathon, July 2026 — 3rd place. Shipped
as the installable package `plateau-breaker`, Apache-2.0.

---

## What changed, and why

| Was | Now | Why |
|---|---|---|
| "Passing tests 121" | **198** | 121 was the count mid-hackathon. The suite grew to 165 by the end of the hackathon work and to 198 with the packaging tests. |
| "installable package `plateau`" | **`plateau-breaker`** | `plateau` on PyPI is an unrelated project (Data Engineering Collective). `pip install plateau` installs someone else's library — the original claim could not be made true under that name. |
| "Live demo — 2 machines, distributed" | "Real traces evaluated — 148" | The two-machine demo still happened and is still mentioned in the body. But the strongest evidence is now the TRAIL evaluation, and a stat tile is where a reader looks first. |
| "so autonomous agent loops can be **stopped**" | "can be **caught**" | At false-trip 0.54 (0.38 now) the shipped default does not stop anything; it reports. "Stopped" would describe `enforce=True`, which is opt-in. |
| Validation section claimed the suite and the demo | Adds the TRAIL result, including the 0.63 / 0.54 numbers and the parameter finding | The repo's own README leads with these. A portfolio that omits them says something different from the artifact it links to — and the contradiction is more interesting than the original claim. |
| "121 validation suite" framing as the headline proof | Reframed around what the evaluation *found* | Reviewers who work on agents will ask about false-trip rate. Answering it first reads as rigour; being asked reads as an omission. |

**Left alone deliberately:** the problem statement, the two design choices, and
the offline-embeddings rationale are all accurate and unchanged.

**One caveat on the self-calibrating baseline paragraph.** It is true as written
— the calibrator does adapt per-agent. But the sweep found `k_sigma`, one of its
two dials, inert across every value tested, and 3 of 4 measured profiles hit a
hard clamp rather than the statistics. So the calibration is real but the
*evidence that it is load-bearing* is thinner than the paragraph implies. It is
defensible in a portfolio; it is not something to claim as a proven result in an
interview without that qualifier.
