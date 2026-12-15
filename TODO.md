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
- Share the spare CPUs out to a continuous run's last jobs while its refill
  waits on a service that caps the assignments one holds below the CPUs, as
  mersenne.ca does at five. While more numbers may come, a last job holds just
  what it needs, so with eight CPUs and a cap of five, three idle for as long as
  the cap holds.

## Longer-Term Features

- Add a utility to calculate and verify aliquot or other sequences, reusing the
  factoring infrastructure.
