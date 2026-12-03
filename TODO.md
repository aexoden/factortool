# TODO

Potential improvements, roughly in implementation order. Items may be revised or
dropped as findings change the priorities.

## Performance and Model Design

Resolve these questions before designing the SQLite schema; implement changes
that need richer statistics or different saved progress after the migration.

- Measure how ECM's throughput depends on its job layout, as
  `benchmark-threads` did for the final methods, by adding ECM to it with a
  fixed number of curves at each level. The ECM cutoffs weigh ECM against the
  final method, so both need to be measured before their costs can be compared
  under the job layouts factortool will use.
  - Note: `benchmark-threads` now times ECM (`--methods ecm --ecm-levels`),
    running a fixed number of curves a composite (by default 8 a CPU) at each
    level's B1, so the measurements remain to be made, for example with
    `--ecm-levels 20,25,30,35 --digits 90,100` on the same pinned CPU sets as
    the final methods.
- Compare YAFU's GGNFS and hybrid CADO/msieve NFS modes, including their minimum
  practical digit counts and failure modes. Determine whether to support both
  and whether the minimum digit count should be configurable.
- Review whether time estimates should cover finding the first factor or
  completing the factorization, including how cofactors inherit prior work.
- Design final-method selection around multiple samples and uncertainty rather
  than single timings. Consider a dedicated tuning mode to reduce interference
  from unrelated CPU load, and identify the per-run data needed. Reconsider
  whether `max_siqs_digits` is still needed to keep SIQS from being sampled at
  sizes where a run would take days. Final methods will run as concurrent jobs
  (see the note), so each run must record its thread count, the number of jobs
  running alongside it and the CPUs they shared, as concurrency changes a run's
  time. Costs must then be compared in CPU time rather than wall time, so that
  a single-threaded job running beside others can be weighed against ECM using
  every CPU, and so that runs at different thread counts can be pooled instead
  of each count being sampled separately.
  - Note: `benchmark-threads` measured on a Ryzen 9 9950X pinned to one CCD
    (December 2026). Throughput relative to one job using every CPU, paired on
    the same composites, as 4 CPUs (cores 12-15) / 8 CPUs (cores 0-7):

    | Method   | Digits | Best layout | Gain over one job |
    | -------- | -----: | ----------- | ----------------- |
    | SIQS     |     60 | 1 thread    | 1.7× / 2.5×       |
    | SIQS     |     70 | 1 thread    | 1.3× / 1.5×       |
    | SIQS     |     80 | 1-2 threads | 1.0-1.1× / 1.15×  |
    | SIQS     |     90 | any         | 0.95-1.03× / -    |
    | YAFU NFS |     90 | any         | 1.0× / 1.1×       |
    | YAFU NFS |    100 | any         | 1.0-1.1× / -      |
    | CADO-NFS |     90 | 1 thread    | 1.05× / 1.2×      |
    | CADO-NFS |    100 | 1 thread    | 1.06× / -         |

    SIQS ratios varied by only a few percent between rounds, so three rounds
    were enough. The NFS figures are from a single round, run one layout
    after another, but every composite showed the same ordering. Running one
    single-threaded job per CPU was never more than about 6% slower than the
    best layout and up to 2.5× faster, so a simple rule (one thread per job,
    with spare CPUs going to the last jobs of a batch) captures nearly all of
    the gain without per-machine tuning. Adding SMT siblings to 4 cores
    (12-15,28-31) gave about 25-30% more SIQS throughput with the same
    pattern. Comparisons across CPU sets are confounded by the CCDs differing,
    so they say nothing reliable about crossing the CCD boundary; independent
    jobs shouldn't suffer much from it, unlike one job threaded across both.
    On the same composites, YAFU NFS was about 1.4× as fast as CADO-NFS at 90
    digits and 1.75× at 100, and SIQS about 3× as fast as YAFU NFS at 90.
- Redesign preprocessing cutoffs so trial factoring, rho, P-1 and ECM can each
  be skipped when they offer no measurable benefit. Choose between theoretical
  probabilities and observed results that adapt to changing input distributions.
  Account for prior stages and throughput at different thread counts, and use a
  consistent model in the analyzer. Must be careful to consider the effects of
  multithreading.
- Review ECM curve counts and B1 bounds, including the value of the lowest
  levels and differences with AVX-ECM. Define how saved work and statistics
  remain meaningful when the schedule changes, and whether levels can map to
  YAFU's `-work` option. May want to consider taking into account whether YAFU
  is internally using AVX-ECM or not.
  - Note: YAFU's AVX-ECM runs 8 curves at once on each thread, rounding up the
    count it is asked for (16 curves on 4 threads ran 32, on a C80), so at the
    lowest levels, where `ECM_CURVES` asks for a single curve, factortool runs
    at least 8 per thread, and the statistics time those rather than the
    schedule's curves.
- Evaluate storing repeated factors once with an exponent. Adopt this only if
  the benefits justify the complexity, and decide before the schema is finalized.

## Persistent State

- Move assignments, pending submissions, statistics, batch state and tool state
  into a single SQLite database, with migration of existing state. Use
  transactions in place of journal compaction and atomic file rewrites. Design
  the schema around the preceding decisions, including individual run timings,
  timestamps, factor representation and versioned ECM schedules.
- Retain unfinished FactorDB work so it can resume across invocations, using
  the same progress storage as assignments.

## Factoring Changes After the Migration

- Implement robust final-method selection and the revised preprocessing cutoffs,
  including any tuning mode and analyzer changes agreed on during model design.
- Run final methods as concurrent single-threaded jobs, giving the CPUs left
  idle at the end of a batch to the jobs still running, and record each run's
  layout as the model design calls for. Weigh the memory of concurrent NFS jobs.
- Apply the revised ECM schedule with migration of saved progress and statistics.
  Map retained work to YAFU's `-work` option if the levels support it.
- Compare standard and yafu modes before changing the default. Tune once on a
  representative set of random or pretested composites, then evaluate across
  input regimes. Include retained-work handling in the comparison.
- Consider a depth-first standard mode if it offers benefits beyond yafu mode
  and retained progress. Evaluate its effect on concurrency and interrupted work.
- Support mersenne.ca's ECM-only pretest assignments, reusing per-composite
  progress tracking and the revised ECM schedule.

## Longer-Term Features

- Add continuous operation while retaining one-batch mode. Decide between an
  outer loop and a replenished work queue. Rework submission retries and
  recovery after backend refusals for a process that no longer relies on the
  next invocation to retry pending results.
- Add an alternate-screen terminal dashboard, preferably alongside continuous
  operation, using SQLite to read state while factoring continues.
- Add a utility to calculate and verify aliquot or other sequences, reusing the
  factoring infrastructure.
