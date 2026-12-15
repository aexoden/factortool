# TODO

Potential improvements, roughly in implementation order. Items may be revised or
dropped as findings change the priorities.

## Standards

- Type check with mypy on Windows in CI, as the norms standards' Operating
  Systems section asks. Until then, the mypy job's matrix leaving out Windows is
  a temporary allowance. `uv run mypy --platform win32 .` lists the code to fix:
  three early returns in `tools.py` (`_tool_cpu_time`, `_exited` and `_meter`'s
  `read`), a redundant `cast` in its job-object code, POSIX-only calls in
  `reaper.py`, `tools.py`'s process group killing and `cpu_time.py`'s `/proc`
  reader, tests that pytest skips on Windows but mypy still checks, and the
  early returns in `tests/test_http.py` and `tests/test_util.py` that were meant
  to work around mypy but leave the rest of their tests unreachable on Windows.

## Factoring Changes After the Migration

- Compare standard and yafu modes before changing the default. Tune once on a
  representative set of random or pretested composites (real inputs, unlike the
  `tune` command's seeded ones), then evaluate across input regimes. Include
  retained-work handling in the comparison.
- Consider a depth-first standard mode if it offers benefits beyond yafu mode
  and retained progress. Evaluate its effect on concurrency and interrupted
  work. The job-order simulation (`tests/simulation.py`) found that taking the
  largest number's next step first cuts idle CPUs and completion times in
  batches of similar sizes but delays the smaller numbers of mixed ones, so a
  hybrid that orders by size only within a batch of uniform sizes may be worth
  adding.
- Support mersenne.ca's ECM-only pretest assignments, reusing per-composite
  progress tracking and the revised ECM schedule.

## Longer-Term Features

- Add a utility to calculate and verify aliquot or other sequences, reusing the
  factoring infrastructure.
