# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/2.0.0/),
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `job_order`, or `--job-order` for one run, chooses the order a run works on
  its numbers in: `largest` first at each step (the default, as before),
  `smallest` first, or `depth`, putting each number's steps ahead of the next
  number's, smallest first.
- `--continuous` keeps a run going rather than ending it after one batch: before
  the numbers in hand run short of the CPUs, early enough by how many ended
  during the last fetch, or the rate they end and how long a fetch takes, it
  fetches more, giving up a CPU to its work but not while it waits on the
  backend, so the CPUs neither idle nor are shared out among the last numbers as
  a batch's end would have them. Each fetch is of about a minute's work, at
  least two numbers a CPU, and the numbers in hand are kept to
  `--target-duration`'s work as far as that keeps every CPU busy, so that each
  is back within about that. It runs until interrupted, its `--time-limit`
  passes or a backend refuses it, and the first Ctrl-C finishes the numbers in
  hand. Each refill retries the results that failed to submit, and once an hour
  the run refits its costs from the runs recorded since, its own and `tune`'s,
  in a low-priority process of its own.
- `--dashboard` fills the terminal with what each CPU is running and on which
  composite, against the time it is expected to take, the numbers in hand and
  their sizes, those factored and how fast, each method's runs, splits, share
  split, failures and CPU time, the results waiting to be sent, the backend's
  assignments and rate limit, the tools failing in a row and the latest splits,
  side by side on a wide terminal, with the latest log lines below; the jobs go
  in two columns where the terminal is too short for a row for each CPU. Its
  heading says when what it shows may be stale: how long the state has gone
  unread, or that it was drawn late as the machine was too busy. As it ends, it
  prints the warnings and errors logged and the last lines of the log. The state
  database records the numbers the running session takes on and how each ends,
  which the dashboard reads.
- A mersenne.ca backend, which works composites assigned by the mersenne.ca
  Aliquot composite service. Choose it with the new `backend` setting (or
  `--backend`), set `gimps_login`, and pace its requests with
  `mersenne_ca_request_interval`. It requires `--max-digits`, submits only
  complete factorizations, and keeps its assignments in the state directory so
  that a later run can resume them, without repeating the work already done on
  their remaining composites in `standard` mode. An assignment is worked until
  it expires, an hour after it was fetched, when any tool still running on it is
  abandoned. An automatically sized batch is sized for at most half that hour,
  so that it finishes before its assignments expire, and a `--batch-size`
  expected to take longer than the hour is warned about. `--no-new-work` works
  only the retained assignments without fetching more. The ECM pretesting the
  service reports for a composite isn't repeated: `standard` mode skips the ECM
  levels it covers, and rho and P-1 with them, and `yafu` mode passes YAFU as
  `-work` the t-level it amounts to with any ECM a `standard`-mode run left on
  the composite. When the service hands out no work while the run holds
  assignments, as it limits how many one holds, the run asks again as soon as
  one of them ends rather than after the usual 65 seconds.
- YAFU's built-in NFS as a final factoring method, enabled with `use_nfs_yafu`.
  A run in which YAFU doesn't run its own NFS, as when it falls back to SIQS
  without its GGNFS sievers, counts as a failure of YAFU rather than being
  recorded as NFS.
- `--max-digits` limits the size of fetched composites, and `--max-threads`,
  `--backend`, `--factoring-mode` and `--log-level` override the corresponding
  settings for a single run. The analyzer also accepts `--log-level`, and
  `--backend` to analyze another backend's composites.
- `--time-limit` sets when no more factorizations are started, and
  `--hard-time-limit` sets when the running ones are abandoned.
- `--version`, with the version taken from git when the package is built.
- Results are recorded in the state directory as soon as they are ready. One
  that fails to submit five times, or is still unsent when a run ends, is
  submitted at the start of the next run. Unsent FactorDB results are discarded
  after 30 days. A number whose result is still to be sent isn't fetched again
  meanwhile.
- FactorDB receives partial factorizations when a run ends after finding some
  but not all factors of a number, and submissions are sent in batches.
- Rate limits a service imposes are respected across runs.
- YAFU and CADO-NFS each run in a temporary directory under the new `work_path`
  setting, which is cleaned up afterwards, so their working files no longer
  collect beside YAFU or under the system temporary directory. A copy of
  `yafu.ini` (the one next to YAFU, or `yafu_ini_path`) is placed in each.
- Requests carry a User-Agent naming factortool, its version and the configured
  account, which the `user_agent` setting can replace.
- A second instance using the same state or working directory exits with status
  3 rather than running alongside the first.
- Arguments, settings and tool paths are checked before any work is fetched.
- When the backend has no work to hand out, the fetch is retried with backoff.
- A YAFU or CADO-NFS run lasting more than half an hour is noted in the log, and
  again every half hour until it ends.
- A YAFU or CADO-NFS run that uses ten times the CPU time its measured runs near
  its size suggest, or without them fifty times a rough guess, and at least a
  minute either way, is killed as having run away, as YAFU's SIQS can stall for
  ever. The CPU time is its whole process tree's, so a busy or suspended machine
  doesn't trigger it; where it can't be measured (CADO-NFS on systems other than
  Linux and Windows), wall time is held to the limit divided by the run's
  threads, and at least a minute, instead. A run that runs away is warned about,
  doesn't count as a failure of its tool, and isn't a timing for the costs. In
  `standard` mode its composite is finished with YAFU's `factor()` on the same
  CPUs, even after a restart; that run isn't a timing for the costs either, and
  the composite is left out of the chances of finding factors. A number on which
  `factor()` then fails or runs away too, or runs away in `yafu` mode, is left
  unfactored and its assignment given up. `tune` replaces such a run with
  another, and stops with an error once a method has run away three times in a
  row.
- A composite on which AVX-ECM reports a zero result without splitting it, as it
  does when every factor is small, is finished with YAFU's `factor()` in the
  same way, rather than run through further levels of ECM. The run is recorded
  as having found it smooth, isn't a timing for the costs, and the composite is
  left out of the chances of finding factors; `tune` makes another run in place
  of such a run. GMP-ECM reports no such thing, so this applies only where YAFU
  runs ECM with AVX-ECM.
- A final factoring method, or YAFU's `factor()` in `yafu` mode, that leaves a
  composite factor is warned about, as it may point to a problem with the tool
  or how it is run.
- Every run of a factoring method is recorded in the state database: the
  composite and whether it came from the backend as it is or as a factor of one
  factortool split, the method, its threads, when it started, how long it took
  and the CPU time it used (including that of its helper processes, among them
  CADO-NFS's workers, which leave its process tree, though a CADO-NFS run's is
  left unrecorded on systems other than Linux and Windows), how it ended (a
  split, no factor, found smooth, a tool failure, run away or abandoned) and the
  factors it found. ECM records B1, B2, the curves run and the engine of each
  stage (AVX-ECM or GMP-ECM), with B2 worked out as GMP-ECM chooses it where it
  runs stage 2 to its default, which YAFU doesn't report. The pretests record
  the parameters they're given, YAFU's NFS the large prime bounds it chose, and
  CADO-NFS its parameter file. Each invocation records its backend, fetch
  options, the CPU it ran on, and the versions of YAFU (with the GMP-ECM and GMP
  it was built with, how many polynomials its rho runs, 8 in builds with its
  vectorized rho, and whether its P-1 is GMP-ECM's or its vectorized P±1, and
  how far that runs stage 2) and CADO-NFS, the latter as the revision its
  programs report once it has run. Of the production runs, only those still read
  are kept, about the latest 1000 of each step at each size with each CPU and
  tool version run in the last 30 days, so the database doesn't grow without
  bound; every `tune` run is kept.
- A `tune` utility, which measures how long each step of `standard` mode takes
  over a range of sizes (or a single size) on generated balanced semiprimes,
  from 20 digits to `--max-digits` unless `--min-digits` starts it higher, and
  records the runs in the state database as tuning runs. It runs until the
  expected cost of factoring a composite of each size is known to within 10%, or
  a precision given with `--precision`, each step's uncertainty counting by its
  share of that cost, so that the final method and the ECM levels near where ECM
  stops are measured closely and the cheap steps only a run or two near each
  size. ECM runs in batches of 8 and of 32 curves, as many of each near each B1
  and size, so that few runs find the factor and the fixed cost of a run is told
  from its curves', and each run informs the levels near its B1 too. A run of
  rho, P-1 or ECM is valued by its chance of not finding the factor and stopping
  early, from theory and then from how often its runs near the size did, and a
  step whose runs mostly find the factor at a size isn't measured there or
  below, where `factortool`, by the same rule, costs it as at the smallest size
  its runs went in full, so that tuning a range downward needs no runs of it
  there. Each run is the one that brings the sizes closest to that per second of
  CPU time, so the smallest sizes are measured first, and a range already tuned
  needs no runs when tuned again; no run is repeated more often between refits
  than its own size needs. A final method's first run is made at the smallest
  size where it is short, and a method with runs at one size is run once more
  about five digits above, so that whether it may be the cheapest is decided
  from its own runs; where no first run is short enough, it isn't run, and the
  report says how long one would take. A final method dearer than another is
  measured only where it is expected to cost no more than twice as much and the
  uncertainty in the two costs leaves it possibly cheaper, and so through where
  it becomes the cheapest; it runs on the threads `factortool` would give it.
  Every run's time is predicted (a step's first run from a rough guess), a long
  run is logged with its estimate, each run is logged as it ends with its time
  beside the estimate, and none is started that is expected to end after
  `--time-limit`. Tuning logs as it starts how many sizes are settled, once its
  runs are under way a rough forecast of the time it takes to settle them all
  (at least, while it forecasts runs at sizes a step has no runs near, whose
  time it can't tell and leaves out), then the sizes each refit settles, and
  every five minutes its status: what each CPU is running and for how long, the
  sizes settled, the runs made and the time left. `--dashboard` shows these
  instead in a panel at the foot of the terminal, kept up to date, with each
  size's progress. A cost runs don't narrow is given up on rather than run for
  ever. A size is settled only once `factortool` chooses each of its steps from
  measured costs, and a step with no runs near that couldn't move its expected
  cost by a tenth of the precision doesn't keep it from settling. Once no other
  run is needed, it checks what its batches of ECM predict of the whole levels,
  or minute-long parts of them, that `factortool` runs: in each range of B1 its
  estimates are drawn from, one level `factortool` runs as more curves than a
  batch is run as `factortool` would, at the largest size planned to run it. It
  logs each check as it ends beside what the other runs alone predict of it,
  with a warning where it lies outside the interval 95% of runs do, and reports
  them all at the end. `--plan` lists the runs it would make and their predicted
  time without making any. It ends with a table of each size's plan, expected
  cost and how closely that is known, and a summary of the final method chosen
  by range of sizes. Where every size is settled, it says so and nothing more;
  where some aren't, each row gives the main reason in a few words, and below
  the table each reason is explained once for all its sizes: what keeps them
  from settling (such as a step with no runs near, one left out with
  `--methods`, or one the runs made didn't narrow), what it means for
  `factortool`'s plan there (the built-in policy deciding, a final method it
  won't choose, or a plan from costs known less closely than asked), and what to
  do about it, such as tuning smaller sizes first or a longer `--time-limit`;
  where a tool failure stopped it, it says so. On a terminal the table fits its
  width, shortening a reason rather than cutting it. A run of at least a second
  that spent too little of its time on its CPUs, as other work competed for
  them, is warned about and left out of the costs. Its own work, fitting the
  costs and choosing the runs, never shares a CPU with the runs it times. It can
  run alongside `factortool` on other CPUs.
- In `standard` mode, each step is chosen by the expected cost of completing the
  composite, counting the work any factor it finds leaves, from the costs
  measured and the chance, from theory, that the step finds a factor of each
  size. Rho, P-1 and each level of ECM are skipped where they aren't worth their
  cost, so that ECM may start above its lowest levels and skip some between
  those it runs, ECM stops where finishing the composite costs less, and the
  final method is the cheapest. Trial factoring always runs first: it costs next
  to nothing, and YAFU's SIQS can loop forever on a composite of the small
  primes it finds. A step's cost at a size is estimated from the runs within a
  few digits of it, `tune`'s and `factortool`'s own alike, each costing its wall
  time times its threads, and those that other work slowed down left out. How a
  final method scales with threads is fitted from runs on different numbers of
  threads near a size, and from the CPU time of each run on several threads,
  whose threads idle for the share of it that stays on one, less the CPU time
  CADO-NFS's server takes beside its clients, as its runs on one thread show it.
  A level of ECM costs a fixed part, YAFU's start-up and what else a run pays
  once, and its curves, each estimated from the runs of ECM near both its B1 and
  the size, whatever number of curves they ran, so `tune`'s batches and
  `factortool`'s whole levels count alike, while runs of AVX-ECM and GMP-ECM,
  whose curves cost very differently, are kept apart. A level's curves are
  counted as YAFU rounds them up for AVX-ECM. A step with no cost near a size
  follows a built-in policy, which runs every pretest, ECM to a third of the
  composite's digits, and NFS, if enabled, on composites of more than 95 digits.
  A cofactor with no final cost near its size is taken to cost what the nearest
  larger size with one does, and with none, the built-in policy decides the
  composite's steps. A composite a final method leaves gets the same choice of
  ECM or a final method as any other.
- `factortool` measures for itself what its batch's sizes still lack, as real
  work that may still find factors: once a composite is to be finished, it may
  run another final method that may be the cheapest but whose cost there is
  uncertain, or has never run and a first run there is short, as `tune` judges
  it, in place of the cheapest, or the next level of ECM beyond those chosen.
  The sizes are assessed as `tune` assesses its range, and the measurement that
  brings them closest to being settled per second of extra CPU time is made, for
  as long as they are uncertain. On average across batches, exploring is charged
  at most the new `explore_share` setting's share (5% by default; 0 turns it
  off) of what the batch's composites would cost if their steps before the final
  method found nothing; a method with no cost near a size is charged ten times
  its projection, and run there at most once a batch. The first time a batch
  measures a final method with no cost near the size, it may go over that,
  unless the method's recent runs there failed or were slowed by other work. A
  method is never run expected to cost more than twice the cheapest, where it
  may not end before its number's assignment expires or `--hard-time-limit`, or
  in a job holding too few CPUs for it, and one that fails isn't tried again in
  the batch. When the batch's sizes aren't settled, the log says once what they
  lack and the `tune` command that would measure it. The analyzer shows what is
  measured at its size and why.
- How much pretesting a backend's composites have had elsewhere, which isn't
  reported, is fitted to what `factortool`'s work finds on them, favouring the
  latest, so that on composites that are likely pretested already, such as
  FactorDB's often are, ECM skips the levels that pretesting has likely covered
  and stops sooner, and each composite's own failed steps make that likelier.
  How much more often ECM's curves find factors than theory says is fitted to
  `tune`'s runs. The new `theoretical_chances` setting uses theory alone
  instead.
- A final method's job, or in `yafu` mode a number's, that would take longer
  than the new `max_job_duration` setting (or `--max-job-duration`, both by
  default ten minutes) on one thread is given the fewest CPUs on which it is
  estimated to take no longer, as is one that would otherwise outlast its
  assignment's expiry or `--hard-time-limit`. It waits for them to be free,
  ahead of the jobs queued after it, but meanwhile the jobs queued after it that
  are estimated to end before it could start run on the CPUs it can't yet use,
  which delays it only where one of them runs longer than estimated. One whose
  method has no runs anywhere gets every CPU above 95 digits. In `standard`
  mode, a final method needing several threads is costed on them, allowing for
  the efficiency threading loses, so that the method chosen, and the ECM before
  it, account for it. A job is sized for the method it runs, one measured in
  place of the cheapest included, and a method tried in another's place runs on
  no more threads than it needs. A number sure to outlast its assignment's
  expiry even on every CPU isn't finished, as its work would be thrown away, and
  its assignment is given up so that later runs don't resume it. The analyzer
  shows the threads each final method runs on and how long it takes, and takes
  `--max-job-duration` too.

### Changed

- **Breaking:** FactorDB is now reached through its JSON-RPC API.
  `factordb_username` and `factordb_password` are replaced by
  `factordb_api_token`, found on your FactorDB account page, and
  `factordb_response_path` and `factordb_session_path` are gone. Remove the old
  settings and set the token.
- A FactorDB fetch is a random sample of the composites with the fewest digits
  in the range, moving on to larger sizes as the smallest run out, so that users
  working on the same range rarely collide. `--sequential` fetches the smallest
  composites first as before, as does `--skip-count`, which now implies it. A
  fetch asks for up to 50,000 composites at once (1,000 with `--skip-count`), up
  from 50.
- **Breaking:** Settings not given in `config.json` take the defaults in
  `config.dist.json` (renamed from `config.json.dist`), and an unrecognized
  setting is now an error. Only `backend` (new, and required: add
  `"backend": "factordb"` to keep working as before), `max_threads` and
  `yafu_path` must be set. Starting again from `config.dist.json` and copying
  over your values is the easiest way to upgrade.
- **Breaking:** `factordb_cooldown_period` is renamed
  `factordb_request_interval`, and is now the minimum time between any two
  requests, retries included, rather than the delay before a retry. Rename the
  setting in `config.json`.
- **Breaking:** State now lives in the directory set by `state_path` (`state/`
  by default), and `stats_path` and `batch_state_path` are rejected. The batch
  sizes, unsent results, rate limits, assignments and tool failure counts are
  kept in a SQLite database, `factortool.db`, which is updated in transactions
  so that a run killed at any point leaves it intact. Remove the old settings,
  and delete 0.1.0's `batch_state.json`: it measured a single rate, which
  doesn't carry over, so the batch size is measured afresh.
- **Breaking:** The statistics in `stats.json` are no longer read or written, as
  the steps are chosen from the costs `tune` measures instead. Run `tune` up to
  the sizes you factor; until then, the costs come from production runs as they
  are made. `stats.json` can be deleted. `max_siqs_digits` is rejected, as SIQS
  is chosen by its cost at any size; remove the setting.
- **Breaking:** Results files are no longer written, and `result_output_path` is
  rejected, as every factoring run and the factors it found are recorded in the
  state database instead. Remove the setting; existing results files can be
  deleted or kept as they are.
- **Breaking:** CADO-NFS is used only when `use_nfs_cado` is `true`, and
  `cado_nfs_path` is needed only then. A configuration that sets `cado_nfs_path`
  must also set `use_nfs_cado`, so one from an earlier version is rejected
  rather than silently stopping CADO-NFS. Set `use_nfs_cado` to `true` to keep
  using CADO-NFS.
- **Breaking:** Log messages go to standard error rather than standard output,
  and the level is set by the new `log_level` setting (or `--log-level`), which
  defaults to `INFO` rather than `DEBUG`. `LOGURU_LEVEL` no longer has an
  effect.
- **Breaking:** Exit statuses are renumbered so that only 0 means it is safe to
  run again. A run that reaches its time limit exits 0 (was 3), an interrupt
  exits 130 (was 2), and invalid arguments or configuration exit 2 (was 1).
  Repeated YAFU or CADO-NFS failures exit 4 (YAFU was 5), a backend refusing a
  request exits 5 and is contacted no further, and the other statuses are
  described in `README.md`. In the analyzer, invalid input now exits 2 (was 1)
  and missing data exits 1 (was 2). A shell loop that checked for status 2 would
  now stop on a configuration error but carry on after Ctrl-C, so loop while
  `factortool` succeeds instead, as `README.md` shows.
- **Breaking:** Options are spelled with hyphens rather than underscores, as in
  `--min-digits`, `--batch-size`, `--skip-count`, `--target-duration` and
  `--config-path`, and must be spelled out in full rather than abbreviated. An
  old spelling is rejected with a message giving the new one. Update the options
  in scripts and shell loops.
- Repeated interrupts escalate: the first stops fetching (and ends any wait for
  work at once), the second stops starting factorizations, the third abandons
  the running tool, killing its helper processes too (other than CADO-NFS's
  workers on systems other than Linux and Windows), and a fourth exits
  immediately. Short of the fourth, the results in hand are submitted before
  exiting, though after the third, not if that means waiting out a rate limit.
  SIGTERM, SIGHUP and, on Windows, Ctrl-Break act as the third.
- A YAFU or CADO-NFS failure on one number is logged and the batch continues,
  and a failed final method is retried with another eligible one estimated to
  cost at most twice as much. Only three consecutive failures of the same
  method, counted across runs, end the run.
- The time limit counts from the start of factoring rather than from startup,
  and only a `factordb` run with an automatic batch size is limited to twice the
  target duration by default. Any other run, including one with `--batch-size`,
  now has no limit unless `--time-limit` is given.
- The automatic batch size is measured separately for each backend, factoring
  mode, thread count, digit range, skip count and fetch order, and each keeps
  its own measurement, so a run with different settings no longer starts the
  usual measurement over. The job limit isn't among them: the measurement
  follows a change to it within the hour. In `standard` mode, a selection with
  no measurement yet no longer starts with a batch of one where the costs of its
  steps are known near its size: its first batch is as many numbers as the CPUs
  can factor in the target duration, at what a number costs if its steps before
  the final method find nothing, up to 1,000. It assumes numbers of
  `--min-digits` (on mersenne.ca, of `--max-digits`), and on FactorDB keeps only
  the smallest composites fetched whose costs at their own sizes fit, so that
  larger composites than assumed don't leave the batch unfinished.
- Each ECM level, the final methods and, in `yafu` mode, YAFU's `factor()` run
  on every number at once as jobs of one CPU each (or more for one that would
  take too long, as above), up to `max_threads` at a time, as rho and P-1
  already did, rather than on one number at a time with `max_threads` threads,
  which gets through a batch up to several times faster. In `standard` mode, a
  number goes on to its next step as soon as one ends, rather than waiting for
  the batch to finish that step, so CPUs are left idle only near the end of a
  batch. The earliest step waiting starts first, then the largest number, and
  the last numbers' final methods, or in `yafu` mode their `factor()`, share any
  CPUs that would otherwise be left idle. The log notes when each step starts on
  its first number, with how many numbers are left, in place of a message for
  each stage. ECM always runs single-threaded, but a level estimated to take
  more than a minute is divided into chunks of about a minute: the first takes
  the level's place and runs the rest in turn, while the others run at once on
  CPUs no other job wants, so that a batch of a few large numbers keeps every
  CPU busy during ECM without holding up other numbers. A level without an
  estimate of its cost isn't divided. A chunk that finds a factor drops those
  not yet started, and the cofactor's ECM is chosen afresh, counting the curves
  of the chunks that were running. Each chunk's curves are saved as it ends, so
  a level cut short, or a cofactor's left partway through one, runs and is
  costed for only the curves left, and the failures of a level's chunks count as
  one toward a tool's failures in a row. Up to `max_threads` NFS jobs may now
  run at once, so allow memory for them: about 1 GiB for each CPU up to 120
  digits. A tool that fails three times in a row ends the run once the other
  numbers being factored have finished.
- ECM's schedule is revised: its levels are the t-levels from t15 to t70, each
  with a B1 chosen for AVX-ECM's measured costs and the curves that alone reach
  its t-level, and a level run after others runs only the curves that bring
  their work, with any t-level the backend reported, up to its own, so that the
  work of each level counts toward the next. The levels below t15, which trial
  factoring, rho and P-1 leave almost nothing for and AVX-ECM's batches of 8
  curves ran together, are gone. Runs of the old schedule's B1s still inform the
  new levels' costs.
- Rho takes at most 1,000 gcds on each polynomial, YAFU's `rhomax`, which YAFU
  calls iterations though each gcd follows up to 256 of them, and P-1 runs with
  B1 = 100,000 and B2 = 10^7, given to YAFU explicitly so that `yafu.ini` no
  longer changes them. Rho's limit and P-1's B1 are YAFU's defaults, but P-1's
  B2 was GMP-ECM's default of 39,772,318, which YAFU doesn't report, and is now
  14,897,226 once GMP-ECM has rounded it up, so P-1 is a little quicker and
  finds a little less. YAFU builds with AVX-512 run a vectorized P±1 instead,
  P+1 on 8 bases, each working as P-1 or P+1 for a given factor, two of them
  continued to 19,460,920 in GMP-ECM's P+1 stage 2, which finds a third to two
  thirds more factors of 12 to 20 digits, and `standard` mode counts on that
  where YAFU runs it.
- Every logged number shows its digit count.
- Primality testing is faster.
- factortool requires Python 3.15.2, which uv installs automatically.
- The analyzer reports how `factortool` chooses the steps for a composite of the
  size asked about, from the same costs and chances: each step's cost and how
  many runs near the size it comes from, its chance of finding a factor and
  whether it is run, each final method's cost, the range one run's cost lies in,
  and its status, and the expected cost of completing the composite, a complete
  factorization, with YAFU's own in `yafu` mode to compare. `--pretest-ratio`
  reports a composite the backend says had ECM to that share of its digits, as
  mersenne.ca reports. It leaves the state as it is, and exits 1 without runs
  near the size.

### Fixed

- In `yafu` mode, a composite factor that YAFU's `factor()` leaves, which it
  isn't meant to, is factored further in the same batch, rather than silently
  left for a later one.
- A composite that is a perfect power, or that a prime already found divides
  again, is split without running a method. YAFU's SIQS can't split a power of a
  prime: it may leave one, or report no factor of a perfect power, which set the
  number aside.
- ECM amounts are chosen better: each remaining composite of a number does the
  ECM its own size calls for, rather than all of them doing the amount the
  largest calls for, cofactors below the CADO-NFS minimum no longer run ECM
  until they are factored instead of switching to SIQS, and ECM is skipped
  entirely when none is worthwhile. A composite factor that ECM finds along with
  the cofactor no longer counts the curves that found it as work done on it.
- The automatic batch size no longer stays at one or two numbers for many runs
  after its measurement starts over. Every number factored now counts equally
  toward the measured rate, whatever the size of its batch, and the batch grows
  to the target duration, at most doubling each run, so that an unusually quick
  first number can't lead to an oversized batch.
- Errors in the rho and P-1 workers are no longer silently ignored.
- External tools receive the full environment, less factortool's own Python
  virtual environment, rather than only `OMP_NUM_THREADS`, which is now set to
  the thread count the tool is allowed. factortool's own numerical work runs on
  one thread, so it sets `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
  `BLIS_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS` to 1 where they are unset, and
  sets `NUMPY_MADVISE_HUGEPAGE` to 0, as asking for huge pages could stall its
  start for minutes on a machine whose memory another program had fragmented.
  The tools inherit them.
- FactorDB now receives the largest prime factor even when it occurs more than
  once.
- In `yafu` mode, an interrupt during the last factorization of a batch no
  longer lets the run exit 0.
- The summary no longer counts numbers that were never started, because of an
  interrupt or the time limit, as failures.
- A failure in one of the steps that end a run, such as recording the batch, no
  longer skips the others or submitting results: it is logged, the remaining
  steps still run, and the run exits 6.
- Numbers from the backend that are not composite are discarded instead of being
  worked.
- A `Retry-After` date in any HTTP-date format is understood, as GMT and
  regardless of locale, and permanent HTTP client errors are no longer retried.
- CADO-NFS no longer fails when another CADO-NFS is already running on the
  machine, as its server now listens on a free port rather than always 8001.
- CADO-NFS uses exactly the threads its job is given, running a client of one
  thread for each. It split them among clients of two threads each, so that a
  job given an odd number sieved on one more, taking a CPU from other jobs.
- State files are replaced more reliably on Windows, and a failed write no
  longer leaves a temporary file behind.

## [0.1.0] - 2026-03-08

Initial public release of factortool.

### Added

- Multiple factoring methods: trial factoring, Pollard's rho, P-1, ECM, SIQS,
  and NFS (via CADO-NFS).
- Direct YAFU factoring mode as an alternative to the built-in breadth-first
  search.
- Automatic fetching of composite numbers from FactorDB and submission of
  results via the FactorDB API.
- FactorDB session management with configurable cooldown period.
- Adaptive batch sizing with configurable target duration.
- Statistics collection and analysis for ECM, SIQS, and NFS performance.
- Automatic determination of optimal ECM crossover threshold and SIQS/NFS
  decision based on gathered statistics.
- Analyzer tool for reviewing factorization statistics.
- Configurable time limit for batch runs.
- Graceful handling of interrupts (Ctrl-C), finishing the current factorization
  and submitting results before exiting.
- CLI options for minimum digit count, batch size, target duration, and skip
  count.
- Structured exit codes for configuration errors, interrupts, time limit
  exceeded, and unexpected failures.

[Unreleased]: https://github.com/aexoden/factortool/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/aexoden/factortool/tree/v0.1.0
