# TODO

Potential improvements, roughly in implementation order. Items may be revised or
dropped as findings change the priorities.

## Performance and Model Design

Resolve these questions before designing the SQLite schema; implement changes
that need richer statistics or different saved progress after the migration.

- Design final-method selection around multiple samples and uncertainty rather
  than single timings. Consider a dedicated tuning mode to reduce interference
  from unrelated CPU load, and identify the per-run data needed. Reconsider
  whether `max_siqs_digits` is still needed to keep SIQS from being sampled at
  sizes where a run would take days. Final methods and ECM will run as
  concurrent jobs (see the notes), so each run must record its thread count,
  the number of jobs running alongside it and the CPUs they shared, as
  concurrency changes a run's time. Costs must then be compared in CPU time
  rather than wall time, so that ECM and the final methods can be weighed
  against each other whatever their layouts, and so that runs at different
  thread counts can be pooled instead of each count being sampled separately.
  The costs compared are of completing a composite, as the note under the
  preprocessing cutoffs item describes.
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
  - Note: Estimates are to cover completing a composite, not finding its
    first factor as `stats.py` does now, which ignores the work a split leaves
    and so overstates the lowest ECM levels and the pretests. It also makes
    them comparable with yafu mode, whose times are complete factorizations.
    A composite's state is its digit count and the work done on it, and a
    step's cost from a state is its time plus the expected cost of each
    composite it leaves, from that composite's own state. A cofactor inherits
    its parent's work, and its runs pool with those of fresh composites of its
    size, as ECM's chance depends on the factor's size and the work already
    done. The work inherited must be what was actually run, though: YAFU's
    `ecm()` stops after the batch of curves (8 a thread) that finds a factor
    on its AVX-ECM path, which runs every level unless yafu.ini's `ext_ecm` is
    lowered, and the curves it does run go to the cofactor alone, not to a
    composite factor. Today the composites a split leaves are credited with
    the whole level. Saved progress is instead to record the curves run at the
    current level (YAFU reports them; `parse_yafu_ecm_curves` reads them), so
    that the composites a split leaves resume the level's remaining curves.
    Every composite, whatever left it, gets the same choice of further ECM or
    a final method; today one a final method leaves goes straight to another
    final run, with a warning, as a final method shouldn't leave one at all.
  - Note: `benchmark-threads` measured ECM on the same machine and CPU sets as
    the final methods (December 2026), with 8 curves a CPU on each composite
    (one AVX-ECM batch a thread) and three rounds. Throughput of
    single-threaded jobs relative to one job using every CPU, as 4 CPUs / 8
    CPUs:

    | Digits | Level | Gain over one job |
    | -----: | ----: | ----------------- |
    |     60 |   t15 | 3.3× / 5.2×       |
    |     60 |   t20 | 2.6× / 4.0×       |
    |     70 |   t20 | 2.5× / 3.6×       |
    |     80 |   t25 | 1.9× / 2.5×       |
    |     90 |   t30 | 1.4× / 1.7×       |
    |     90 |   t35 | 1.15× / 1.4×      |
    |    100 |   t35 | 1.2× / 1.3×       |

    Fewer threads a job was faster on average in every case, ordered the same
    way (1, 2, 4, then 8 threads) in all but 2 of 78 rounds, both at t35,
    where 2 threads beat 1 by 0.3%, and rounds differed by only a few percent.
    So one single-threaded job per CPU is best for ECM as for the final
    methods, and matters more. The gain shrinks as B1 grows and widens
    with more CPUs. Single-threaded jobs cost the same CPU time a curve on 4
    and 8 CPUs (about 0.01 CPU-seconds at t25, 0.03 at t30 and 0.10-0.125 at
    t35, from 90 to 100 digits), so they scale with the CPUs and suit
    comparisons in CPU time. At the lowest levels a round took under a
    second, so the cost of starting YAFU is much of the gain, but factortool
    pays it too, running YAFU once for each level of each number.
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
  - Note: Each run is to record the factors it found, from which the model
    derives the size and primality of the composites a split leaves. Once
    runs and their factors are stored, drop the results files written each
    invocation (`result_output_path`), which nobody reads and which reached
    692 MB on one machine in two years, so the new records cost no extra space
    overall. Removing the setting is a breaking change, rejected through
    `Config.reject_removed_settings`.
- Retain unfinished FactorDB work so it can resume across invocations, using
  the same progress storage as assignments.

## Factoring Changes After the Migration

- Implement robust final-method selection and the revised preprocessing cutoffs,
  including any tuning mode and analyzer changes agreed on during model design.
- Run ECM and the final methods as concurrent single-threaded jobs, running
  each ECM level across the batch's numbers as P-1 already is, giving the CPUs
  left idle at the end of a batch or level to the jobs still running, and
  record each run's layout as the model design calls for. Weigh the memory of
  concurrent NFS jobs.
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
