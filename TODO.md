# TODO

Potential improvements, roughly in implementation order. Items may be revised or
dropped as findings change the priorities.

## Factoring Changes After the Migration

- Count the CPU time of CADO-NFS's workers, and kill them when a run is
  abandoned. `cado-nfs-client.py` daemonizes and calls `setsid()`, so its `las`
  and polynomial selection leave CADO-NFS's process tree: `wait4` misses them (a
  65-digit run recorded 6.9 s of 32.1 s), and killing the tool's process group
  at the third interrupt probably leaves them running. CADO-NFS logs each
  worker's PID. On Linux factortool could become a child subreaper and wait for
  those PIDs; CADO-NFS's own "Total cpu" line is a portable fallback that leaves
  out its Python overhead. Windows's job object should already hold them.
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
    to instead, which `-work` needs too, taking work recorded without B2 (all
    imported progress, and runs whose output YAFU silenced) at GMP-ECM's default
    B2.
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
  work.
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
