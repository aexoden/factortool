# TODO

Potential improvements, roughly in implementation order. Items may be revised or
dropped as findings change the priorities.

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
- Keep the model's load and assessment from growing with the state database,
  which they still do in part each batch and analyzer call: on one machine's
  130,800 runs, about 2.4s of the analyzer's 10s. Fit the runs of trial
  factoring, rho, P-1 and the final methods in groups of one size, parameter set
  and threads, as ECM's are fitted (`_EcmRuns.grouped` in `costs.py`), which is
  exact for their fit's linear terms but needs the serial-share observations
  summed too. Then speed up reading the runs (`load_cost_runs`) and fitting the
  pretesting weights (`fit_depth_weights`), which go through every run or
  outcome in Python.

## Longer-Term Features

- Add continuous operation while retaining one-batch mode. Decide between an
  outer loop and a replenished work queue. Rework submission retries and
  recovery after backend refusals for a process that no longer relies on the
  next invocation to retry pending results.
- Add an alternate-screen terminal dashboard, preferably alongside continuous
  operation, using SQLite to read state while factoring continues.
- Add a utility to calculate and verify aliquot or other sequences, reusing the
  factoring infrastructure.
