# TODO

Potential improvements, roughly in implementation order. Items may be revised or
dropped as findings change the priorities.

## Persistent State

- Move assignments, pending submissions, statistics, batch state and tool state
  into a single SQLite database, with migration of existing state other than
  the statistics file. Use transactions in place of journal compaction and
  atomic file rewrites. Design the schema around the decisions in the notes
  below and under the later items, including individual run timings,
  timestamps, factor representation and the work done on each composite.
  - Note: Each run is to record the factors it found, from which the model
    derives the size and primality of the composites a split leaves. Once
    runs and their factors are stored, drop the results files written each
    invocation (`result_output_path`), which nobody reads and which reached
    692 MB on one machine in two years, so the new records cost no extra space
    overall. Removing the setting is a breaking change, rejected through
    `Config.reject_removed_settings`.
  - Note: Each run is to record its method, the composite, its start time,
    CPU time and wall time, threads, the CPUs it held, the jobs running
    alongside it, whether it was a tuning or a production run, its outcome
    (a split, no factor, a tool failure, or abandoned), the tool versions,
    the CPU model and CPU set, the parameters it ran with, and the parameter
    set the tool chose where it reports one.
  - Note: The statistics file isn't migrated, as it holds totals rather than
    runs. Today's model keeps using it until fitted costs and chances replace
    that model, after which it is left in place, unread.
  - Note: ECM work is to be recorded as it ran rather than as levels of a
    schedule: each run's B1, B2, curves run and the engine of each stage,
    with a composite's ECM progress the list of that work, so that saved
    progress stays meaningful when the schedule changes. Levels only decide
    the next run, from the t-level the recorded work amounts to. YAFU prints
    B1 and B2 on its AVX-ECM path but not for GMP-ECM or the pretests, so B2
    is derived as GMP-ECM's default and the pretests' parameters are passed
    explicitly. Saved progress migrates approximately, as its completed
    pretests and the current schedule's B1 and curves for each ECM level
    done, with B2 and the engine unknown.
  - Note: Factors are to be stored once with their multiplicity, keyed by
    the record they belong to (a run, a submission or an assignment) rather
    than the number, so that runs on the same composite, or the same number
    pending for two backends, stay apart. The code keeps its lists of
    factors.
- Retain unfinished FactorDB work so it can resume across invocations, using
  the same progress storage as assignments.

## Factoring Changes After the Migration

- Run ECM and the final methods as concurrent single-threaded jobs, running
  each ECM level across the batch's numbers as P-1 already is, giving the CPUs
  left idle at the end of a batch or level to the jobs still running, and
  record each run's layout as the notes on the migration call for. Weigh the
  memory of concurrent NFS jobs.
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
- Add a `tune` command that measures each step's cost, as production timings
  are skewed by unrelated load on the CPUs factortool shares. Built like
  `benchmark-threads`, it runs seeded composites of the sizes it chooses in the
  production layout, on CPUs nothing else uses, SMT siblings included, and
  records its runs in the database as tuning runs. It can run alongside
  factortool on other CPUs. For the final methods it samples where their fitted
  costs are close, near their crossovers, until the choice between them is
  clear, and for ECM and the pretests, each step's cost over the sizes in use.
  - Note: A run's cost is the CPU time of its process tree, which preemption
    by unrelated tasks doesn't inflate as it does wall time, so costs at
    different thread counts pool, and ECM and the final methods are compared
    whatever their layouts. Sharing cores does inflate it: SMT siblings gave
    only 25-30% more SIQS throughput, so a task on a run's sibling CPUs can
    add half to its CPU time unseen, which is why tuning needs its CPUs to
    itself. A single-threaded run whose CPU time falls well below its wall
    time is flagged as contended; runs given spare CPUs at the end of a batch
    can't be checked that way, as their threads idle in single-threaded
    phases.
- Implement final-method selection and revised preprocessing cutoffs from
  fitted costs, with the analyzer reporting from the same model, so that trial
  factoring, rho, P-1 and ECM can each be skipped when they offer no measurable
  benefit.
  - Note: Estimates are to cover completing a composite, not finding its
    first factor as `stats.py` does now, which ignores the work a split leaves
    and so overstates the lowest ECM levels and the pretests. It also makes
    them comparable with yafu mode, whose times are complete factorizations.
    A composite's state is its size and the work done on it, and a step's
    cost from a state is its time plus the expected cost of each composite
    it leaves, from that composite's own state. A cofactor inherits
    its parent's work, and its runs pool with those of fresh composites of its
    size, as ECM's chance depends on the factor's size and the work already
    done. The work inherited must be what was actually run, though: YAFU's
    `ecm()` stops after the batch of curves (8 a thread) that finds a factor
    on its AVX-ECM path, which runs every level unless yafu.ini's `ext_ecm` is
    lowered, and the curves it does run go to the cofactor alone, not to a
    composite factor. Every composite, whatever left it, gets the same
    choice of further ECM or a final method; today one a final method leaves
    goes straight to another final run, with a warning, as a final method
    shouldn't leave one at all.
  - Note: The chance of a step finding a factor combines theory with
    observation. Theory gives the chance that a step with given parameters
    (the trial factoring bound, rho's iterations, P-1's and ECM's B1 and B2,
    the curves run) finds a factor of each size, and a prior on the sizes of
    a composite's factors given the work done on it. Production outcomes fit
    the prior's scale to the input regime, as FactorDB numbers have often
    been pretested elsewhere: each production run records its backend and
    the fetch options in effect (order, skip count, digit range), and the
    scale is fitted per backend, weighting recent outcomes more, so that it
    follows changes in what is fetched. Tuning outcomes stay out of that
    fit, as tuning's composites are balanced semiprimes, but with their
    factors' sizes known they measure any efficiency an engine's curves have
    beyond the theory's, as AVX-ECM's may, which production outcomes can't
    tell apart from pretesting done elsewhere. A setting, off by default, is
    to use the theoretical chances alone, without the fit, as the model does
    anyway before there are outcomes to fit.
  - Note: Costs come from tuning runs. Production runs feed only their
    outcomes (whether a step found a factor, and the sizes of its factors)
    into the model, as contention doesn't skew those. Their timings are kept
    for the analyzer and, from runs that pass the contention check, as a
    fallback where tuning has no data near a size, with a log message that
    the estimate is untuned. Only in that fallback does production run a
    method with no data to sample it, and only within reach of data: a few
    digits beyond the sizes where the method has runs or, with none
    anywhere, below a built-in starting size for the method (for SIQS, YAFU
    NFS's minimum of 85 digits when an NFS method is eligible), and never
    where its extrapolated cost is far beyond the best.
  - Note: Each method's cost is fitted as a smooth function of the
    composite's size, taken as its log rather than its digit count, with
    prediction intervals, pooling nearby sizes rather than sampling each
    digit count apart. The tools switch parameter sets at fixed sizes, which
    may step the cost, so fits are made within each set, with neighbouring
    sets as a prior for one with few runs. Fits use only runs on the current
    CPU model and tool versions, so an upgrade or another machine means
    tuning again. Production takes the method with the lowest predicted cost
    of completing the composite. `max_siqs_digits` is to be removed, as the
    fallback's bound replaces it.
- Review ECM curve counts and B1 bounds with the tuning data, including the
  value of the lowest levels and differences with AVX-ECM, and apply the revised
  schedule. Map retained work to YAFU's `-work` option, as the t-level the work
  recorded on a composite amounts to, omitting a t-level below 1, which YAFU
  reads as a fraction of the input's size.
  - Note: YAFU's AVX-ECM runs 8 curves at once on each thread, rounding up the
    count it is asked for (16 curves on 4 threads ran 32, on a C80), so at the
    lowest levels, where `ECM_CURVES` asks for a single curve, factortool runs
    at least 8 per thread, which the revised schedule should allow for.
- Compare standard and yafu modes before changing the default. Tune once on a
  representative set of random or pretested composites (real inputs, unlike the
  `tune` command's seeded ones), then evaluate across input regimes. Include
  retained-work handling in the comparison.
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
