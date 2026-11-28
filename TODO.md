# TODO

Potential improvements, roughly in implementation order. Items may be revised or
dropped as findings change the priorities.

## Independent Improvements

- Document `--version` and configuration settings in the README, and reconcile
  its Ctrl-C description with the interrupt escalation list.
- Account for mersenne.ca assignment expiry when sizing batches. Consider
  warning when the target duration risks taking more work than can be completed
  within the assignment window.
- Fill remaining test coverage gaps and reduce lint suppressions where practical.
- Review potentially unnecessary settings, including `max_siqs_digits`.
  Removed settings should produce an error explaining what to use instead.
- Evaluate alternatives to Tap for argument parsing. Standardize option names
  on hyphens, preserve exit status 2 for invalid input, and consider parser
  support for range validation.
- Evaluate FactorDB's download endpoint for larger fetches. Account for the
  loss of offsets, random fetching limited to one digit count, and the resulting
  risk of overlapping work between users.

## Performance and Model Design

Resolve these questions before designing the SQLite schema; implement changes
that need richer statistics or different saved progress after the migration.

- Measure thread scaling for SIQS, YAFU NFS and CADO-NFS across digit counts.
  Consider running multiple SIQS jobs concurrently where that improves throughput.
- Compare YAFU's GGNFS and hybrid CADO/msieve NFS modes, including their minimum
  practical digit counts and failure modes. Determine whether to support both
  and whether the minimum digit count should be configurable.
- Review whether time estimates should cover finding the first factor or
  completing the factorization, including how cofactors inherit prior work.
- Design final-method selection around multiple samples and uncertainty rather
  than single timings. Consider a dedicated tuning mode to reduce interference
  from unrelated CPU load, and identify the per-run data needed.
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
