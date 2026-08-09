# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

First release prepared for distribution. Everything below is the work of turning
a hackathon measurement artifact into an installable tool; the detector's
behaviour is unchanged except where noted, and every published number in
`metrics.json` still holds.

### Added

- **`plateau-breaker` CLI.** `plateau-breaker download` fetches the pinned
  encoder snapshot; `plateau-breaker status` reports the model, the resolved
  cache directory, and whether the on-disk revision matches the one this build
  pins. There was previously no CLI, and no way at all to obtain the weights
  from an installed package.
- **`PlateauGuard`** is now part of the package (`plateau_breaker.guard`). It
  was defined inside `examples/langgraph_plateau.py`, despite being the
  integration surface users actually wire up. Two hooks — `before_tool` and
  `after_tool` — around any tool call.
- **Advisory mode**, via `Breaker(enforce=False)` / `PlateauGuard(enforce=False)`,
  and now the default. See *Changed*.
- **`Decision.would_block`** — the state machine's verdict, recorded before
  `enforce` is applied, so telemetry reads identically in both modes.
- **`on_trip` callback**, fired once per opening (transitions 4 and 8), not once
  per refused turn.
- **`idempotent_tools`** on `Breaker` and `PlateauGuard`.
- `plateau_breaker.encoder.PINNED_REVISION`, `resolved_revision()` and
  `default_models_dir()`; `$PLATEAU_MODELS_DIR` override.
- `LICENSE` (Apache-2.0 — declared in metadata since the beginning, but the text
  was never in the repo) and `py.typed`, so the existing annotations are visible
  to downstream type checkers.
- `examples` and `repro` dependency extras; 33 new tests
  (`tests/test_packaging.py`, `tests/test_advisory.py`).

### Changed

- **The package is now `plateau-breaker`, imported as `plateau_breaker`.**
  `plateau` is taken on PyPI by an unrelated project, so the original name was
  never installable.
- **`enforce` defaults to `False`.** On 148 real annotated agent traces (TRAIL)
  Plateau measures recall 0.63 at a false-trip rate of 0.54 — a blocking default
  would halt more than half of healthy runs. The state machine is unchanged;
  only the answer handed back to the caller differs, and `would_block` carries
  the verdict in both modes. **This is a behavioural change for anyone relying
  on `Decision.allowed` to stop an agent**: pass `enforce=True`.
- **`plateau_breaker/__init__.py` exports the real API.** It previously
  re-exported only encoder symbols, so `Detector`, `Breaker`, `Calibrator`,
  `PlateauConfig`, `Reading` and `Decision` all had to be imported from
  submodules.
- **The `Classifier` protocol takes `idempotent`.** Without it the declaration
  was reachable from `Detector.evaluate`/`run` — the offline eval harness — but
  not from `Breaker.observe`, i.e. not from any live agent. This is the one
  mechanism that takes false-trip from 0.50 to 0.00 on the synthetic long
  traces, and it had never been usable in production.
- **Dependencies are ranged rather than `==`-pinned**, so Plateau can coexist
  with other ML packages. The exact set every published number was measured
  against moved to the `repro` extra; determinism (rule 3) is claimed only
  against it.
- Version is single-sourced from `plateau_breaker.__version__`.

### Fixed

- **An installed package could not load its own encoder.** `MODELS_DIR` was
  `Path(__file__).parent.parent / "models"`, which from a wheel resolves to
  `site-packages/models`. Weights now resolve to `$PLATEAU_MODELS_DIR`, then a
  source checkout's `models/`, then a per-user cache. Reproducing `metrics.json`
  from a clone is unaffected.
- A missing snapshot raised an opaque offline-hub error; it now names
  `plateau-breaker download`.
- `THIRD_PARTY_NOTICES.md` omitted `httpx`, `python-pptx` and the three
  `langchain*` packages.
- The TRAIL taxonomy leaf count disagreed between the README (19),
  `eval/trail.py` (17) and `tests/test_trail.py` (17). `metrics.json` says 19.
- The README reported a stale test count.
