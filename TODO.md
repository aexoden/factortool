# TODO

Potential improvements, roughly in implementation order. Items may be revised or
dropped as findings change the priorities.

## Factoring Changes After the Migration

- Compare standard and yafu modes before changing the default. Tune once on a
  representative set of random or pretested composites (real inputs, unlike the
  `tune` command's seeded ones), then evaluate across input regimes. Include
  retained-work handling in the comparison.
- Evaluate the `job_order` policies in production and choose the default: how
  long numbers are held, how many CPUs idle, numbers factored an hour, and on
  FactorDB how many are lost to others factoring them first. The batch
  simulation (`tests/test_job_order.py`) already favours `depth`, but it runs no
  refills and its steps never find a factor, so it misses what `depth` loses
  running a level's ECM chunks side by side, which a factor found ends. Nor does
  it show the cost of final methods needing several CPUs coming up throughout a
  continuous run rather than at a batch's end, each holding back other jobs and
  refills while it waits for its CPUs.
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
