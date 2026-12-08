# TODO

Potential improvements, roughly in implementation order. Items may be revised or
dropped as findings change the priorities.

## Factoring Changes After the Migration

- Measure the memory YAFU NFS and CADO-NFS need at the sizes factortool runs
  them, alone and alongside each other, and decide how to keep concurrent NFS
  jobs within the machine's memory: a setting capping them, a cap worked out
  from the free memory, or none, covering YAFU's own NFS in `yafu` mode too. Up
  to `max_threads` of them can run at once, which `README.md` warns about, and
  jobs that run out of memory would fail three times in a row quickly enough to
  end the run with status 4, as if the tool were broken.
- Review ECM curve counts and B1 bounds with the tuning data, including the
  value of the lowest levels and differences with AVX-ECM, and apply the revised
  schedule. Map retained work to YAFU's `-work` option, as the t-level the work
  recorded on a composite amounts to, omitting a t-level below 1, which YAFU
  reads as a fraction of the input's size.
  - Note: A composite's ECM progress is the work as it ran, and the level it has
    reached is for now found by matching that work against the current schedule
    (`ecm_level_reached` in `progress.py`). Compute the t-level the work amounts
    to instead, which `-work` needs too, taking work recorded without B2 (runs
    whose output YAFU silenced, and progress imported into development databases
    by earlier versions) at GMP-ECM's default B2.
  - Note: YAFU's AVX-ECM runs 8 curves at once on each thread, rounding up the
    count it is asked for (16 curves on 4 threads ran 32, on a C80), so at the
    lowest levels, where `ECM_CURVES` asks for a single curve, factortool runs
    at least 8 per thread, which the revised schedule should allow for.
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
