# factortool

`factortool` is a utility for factoring numbers, primarily for submission to
FactorDB and mersenne.ca.

## Features

- Uses multiple factoring methods, including trial factoring, rho, P-1, ECM,
  SIQS and NFS (via CADO-NFS or YAFU's built-in NFS).
- Automatically measures duration and success rate to determine the optimal ECM
  crossover threshold and the final choice of SIQS, YAFU NFS or CADO-NFS.
- As an alternative to the built-in sequence of methods, can also simply
  directly use YAFU for each fetched number.
- Automatically fetches composite numbers and submits results, either from
  FactorDB or from the mersenne.ca Aliquot composite service.

## Usage

`factortool` currently leverages both [YAFU](https://github.com/bbuhrow/yafu)
and [CADO-NFS](https://gitlab.inria.fr/cado-nfs/cado-nfs) to do most of the
factoring work. As such, you will need a correctly configured installation of
YAFU. For NFS support, you will need either YAFU's NFS configured, or CADO-NFS
installed.

The recommended way to install the program is to have
[uv](https://docs.astral.sh/uv/) installed, and to simply run the program with
`uv run factortool`.

Copy the `config.dist.json` to `config.json` and edit it as appropriate. Only
`backend`, `max_threads` and `yafu_path` are required. If you are using the
`mersenne_ca` backend, you also need to set `gimps_login`, and if you enable
`use_nfs_cado`, you also need to set `cado_nfs_path`. If you set
`cado_nfs_path`, you must also set `use_nfs_cado`. Any other setting left out
takes its default, as in `config.dist.json`. An unrecognized setting is an
error, as is one that has been removed or renamed, whose message says what to
use instead. [Settings](#settings) describes each one.

The configuration and the options below are checked before any work is fetched.
`max_threads` must be at least 1, `yafu_path` must be an executable file, as
must `cado_nfs_path` if `use_nfs_cado` is enabled, and `yafu_ini_path` must
exist if it is set.

You may then run the program. It accepts the following options:

- `--help` (or `-h`): List the options and exit.
- `--version`: Show the version of `factortool` and exit, without reading the
  configuration.
- `--config-path`: To specify a configuration file other than config.json.
- `--backend`: The backend to use, overriding the `backend` setting for this
  run. One of `factordb` or `mersenne_ca`.
- `--factoring-mode`: The factoring mode to use, overriding the `factoring_mode`
  setting for this run. One of `standard` or `yafu`.
- `--log-level`: The minimum level of log messages to show, overriding the
  `log_level` setting for this run. One of `TRACE`, `DEBUG`, `INFO`, `SUCCESS`,
  `WARNING`, `ERROR` or `CRITICAL`, in any case.
- `--max-threads`: The number of CPUs to use, overriding the `max_threads`
  setting for this run. Must be at least 1.
- `--min-digits`: The minimium number of digits fetched composite numbers should
  have. Must be at least 1.
- `--max-digits`: The maximum number of digits fetched composite numbers should
  have. Required by the mersenne.ca backend.
- `--batch-size`: The number of composite numbers to fetch. A value of 0
  (default) attempts to use an automatic batch size to meet a target time. With
  a nonzero value on `mersenne_ca`, a warning is given if the rate measured for
  the same selection suggests the batch will take longer than the assignment
  lifetime.
- `--target-duration`: The number of seconds to target when using an automatic
  batch size. Must be positive. The default is 600 seconds (ten minutes). On
  `mersenne_ca`, a batch is sized for at most half the assignment lifetime
  (about 30 minutes), with a warning if that is less than the target, so that it
  finishes before its assignments expire even if it runs twice as long as
  expected. Retained assignments resumed into a batch have less time left, and
  may still expire.
- `--max-job-duration`: The number of seconds a job may take before it is given
  more CPUs, overriding the `max_job_duration` setting for this run, as
  described under [Long Jobs](#long-jobs). Must be positive.
- `--time-limit`: The number of seconds after which no more factorizations are
  started. The run ends once those running finish. A value of 0 means no limit.
  By default, a `factordb` run with an automatic batch size is limited to twice
  the target duration, and any other run has no limit.
- `--hard-time-limit`: The number of seconds after which the factorizations
  still running are abandoned, ending the run. A value of 0 (default) means no
  limit. This is the only protection against a hung tool on `factordb` (on
  `mersenne_ca`, the assignment expiry time will provide a limit), but it will
  also kill a slow factorization, so choose it to suit the largest numbers you
  expect to work on.
- `--sequential`: Fetch the smallest composites from FactorDB first, rather than
  a random sample (see [Backends](#backends)). Not supported by the mersenne.ca
  backend (which chooses the work it assigns).
- `--skip-count`: How many of the smallest composite numbers to skip on
  FactorDB, another way to avoid working on the same numbers as other users.
  Implies `--sequential`, and limits a fetch to 1,000 numbers. Not supported by
  the mersenne.ca backend (which assigns distinct work to each user).
- `--no-new-work`: Work only any retained assignments from a previous run, and
  don't fetch any more. Only supported by the mersenne.ca backend.

An overridden setting is validated as if it were in the configuration file. The
automatic batch size is measured separately for each backend, factoring mode and
thread count (as well as for each digit range, skip count and fetch order). Each
combination keeps its own measurement, so a run with different settings doesn't
disturb the others, and a measurement not updated for two hours is discarded.
Every number factored counts equally toward the measured rate, with recent ones
counting more than older ones. Each batch is at most twice the most numbers
factored in one batch so far, so the batch size works up to the target duration
over several runs rather than trusting the first few numbers.

A new measurement starts with a batch of one, except in `standard` mode where
`tune` or earlier runs give the cost of each step near the size, as described
under [Choosing the Steps](#choosing-the-steps). Then the first batch is as
many numbers as `max_threads` CPUs can factor in the target duration (or, on
`mersenne_ca`, the shorter duration above), up to 1,000, at what a number would
cost if its steps before the final method all found nothing, which few do. The
sizes aren't known before fetching, so a number is taken to be of
`--min-digits`, the smallest FactorDB gives, or on `mersenne_ca`, of
`--max-digits`, the largest it may assign. On FactorDB, where the composites
fetched may be larger than that, the first batch then keeps only the smallest
of them whose costs at their own sizes fit the target duration (at least one),
and leaves the rest unworked, so that it doesn't end at its time limit with
nothing finished. Numbers resumed into a batch are always kept.

Log messages are written to standard error. The `log_level` setting (`INFO` by
default) chooses the least severe messages that are shown. `INFO` shows each
factorization, the progress of each batch and a summary of each submission
request, and `DEBUG` adds detail such as each submitted factorization, every
external tool invocation and every HTTP request.

Note that the program itself does not loop. Such functionality may be added in
the future. Until then, `factortool` exits with status 0 only when it is safe to
start the next run, so a shell loop such as the following works well:

```sh
while uv run factortool --min-digits 60 --max-digits 120; do
    sleep 1
done
```

Each run works on random composites between 60 and 120 digits from the smallest
sizes that still have any, with a batch size measured to take about ten minutes.
The options above adjust the selection, the batch size and the time limits.

The loop stops as soon as `factortool` exits with any other status. To pin
`factortool` (and the processes it spawns) to specific CPU cores, prefix the
command in the loop with something like 'taskset -c 12-15'.

To stop the loop, press Ctrl-C. Whichever of the interrupts below ends the run,
`factortool` exits with status 130 (unless an error takes precedence, as listed
under [Exit Statuses](#exit-statuses)), ending the loop. Pressing Ctrl-C again
stops it sooner:

- The first stops `factortool` from fetching any more work, but lets the already
  fetched batch run to completion as normal (subject to the time limit, if any).
  This is usually all that's needed.
- The second gives up on the rest of the batch, but lets each number already
  being worked on finish its current step. That step can still start further
  YAFU or CADO-NFS runs on the number: on its other composite factors, on the
  cofactors a run leaves, or with another final method after one fails.
  Unfinished work is handled as described under [Backends](#backends).
- The third abandons the runs under way, killing every process they started.
  On systems other than Linux and Windows, this misses CADO-NFS's workers,
  which leave its process tree, and keep trying to reach it until killed by
  hand.
- A fourth exits immediately, without saving anything further or submitting the
  remaining results.

Short of the fourth, `factortool` saves whatever results are in hand and submits
them before exiting, first waiting out any rate limit the backend has imposed.
After the third, it doesn't wait for a rate limit, and leaves those results for
the next run. An interrupt that arrives while the results are being submitted
stops the submission, and leaves the rest for the next run.

SIGTERM, SIGHUP and, on Windows, Ctrl-Break act as the third interrupt. Any
signal after the third interrupt or one of these exits immediately, like the
fourth interrupt, except SIGHUP, which is then ignored, as a closing terminal
can send it more than once. A termination signal that was already ignored when
`factortool` started, as under `nohup`, stays ignored.

A YAFU or CADO-NFS run that lasts more than half an hour is noted in the log
with a warning, which repeats every half hour until it finishes. Nothing is done
about it unless `--hard-time-limit` is set.

If YAFU or CADO-NFS fail on a number (by exiting with an error or returning an
incomplete factorization), the failure is logged and the batch continues. A
final factoring method that fails is first retried with another eligible final
method estimated to cost at most twice as much, as described under [Final
Factoring Methods](#final-factoring-methods). If the same method fails three
times in a row, the installation is assumed to be broken and `factortool` exits
with status 4, once the other numbers being factored at the time have finished
(a third Ctrl-C abandons them instead). The count carries over from one run to
the next, and only resets once that method succeeds. A final method that leaves
a composite factor, rather than only primes, is warned about, and the composite
is finished with a final method of its own.

If you are using direct YAFU support (by setting `factoring_mode` to `yafu` in
config.json), I recommend ensuring YAFU's NFS functionality is correctly
configured.

## Settings

The configuration file is a JSON object with the following settings. Relative
paths are taken from the directory `factortool` is run in, not the one holding
the configuration file.

- `backend` (required): Where composite numbers come from and results go. One of
  `factordb` or `mersenne_ca`, as described under [Backends](#backends).
- `max_threads` (required): The number of CPUs `factortool` uses, as described
  under [Concurrent Jobs](#concurrent-jobs). Must be at least 1. Automatic batch
  sizes are kept separately for each value.
- `yafu_path` (required): The YAFU executable. Must be an executable file.
- `cado_nfs_path`: The CADO-NFS script, `cado-nfs.py`. Required, and must be an
  executable file, if `use_nfs_cado` is enabled. If it is set, `use_nfs_cado`
  must be set as well, to `true` or `false`. Default `null`.
- `explore_share`: The share of a batch's expected CPU time that may be spent
  measuring costs that are still uncertain, as described under [Exploring
  Costs](#exploring-costs). From 0, which explores nothing, to 1. Default 0.05.
- `factordb_api_token`: The API token to submit FactorDB results as your
  account. Results are submitted anonymously if it is empty (the default). The
  token is checked when the run starts, and one FactorDB refuses ends the run
  with status 5.
- `factordb_request_interval`: The minimum number of seconds between the starts
  of consecutive requests to FactorDB. Must be at least 0. Default 1.0.
- `factoring_mode`: `standard` (the default) for factortool's own sequence of
  methods, described under [Concurrent Jobs](#concurrent-jobs), or `yafu` to run
  YAFU's `factor()` on each number.
- `gimps_login`: Your GIMPS username, which also identifies you in the
  User-Agent sent to mersenne.ca. Required by the `mersenne_ca` backend. Default
  empty.
- `log_level`: The minimum level of log messages to show. One of `TRACE`,
  `DEBUG`, `INFO` (the default), `SUCCESS`, `WARNING`, `ERROR` or `CRITICAL`, in
  any case.
- `max_job_duration`: The number of seconds a job may take before it is given
  more CPUs, as described under [Long Jobs](#long-jobs). Must be positive.
  Default `null`, meaning ten minutes.
- `mersenne_ca_request_interval`: The minimum number of seconds between the
  starts of consecutive requests to mersenne.ca. Must be at least 0. Default
  1.0.
- `state_path`: The directory holding the state kept between runs, along with
  the lock that keeps a second instance out. It is kept in the SQLite database
  `factortool.db`: automatic batch sizes, unsent results, rate limits imposed by
  the backends, mersenne.ca assignments and the pretesting it reported, tool
  failure counts, and a record of every factoring run with the factors it
  found, which the steps are chosen from. The [thread
  benchmark](#thread-benchmark) also keeps its measurements here by default. The
  `stats.json` earlier versions kept here is no longer used, and can be deleted.
  Default `state`.
- `theoretical_chances`: Whether to take the chance of each step finding a
  factor from theory alone, as for composites with no pretesting elsewhere,
  rather than fitting it to what factortool's work has found, as described
  under [Choosing the Steps](#choosing-the-steps). Default `false`.
- `use_nfs_cado`: Whether CADO-NFS may be used as a final factoring method.
  Default `false`.
- `use_nfs_yafu`: Whether YAFU's built-in NFS may be used as a final factoring
  method. Default `false`.
- `user_agent`: A replacement for the User-Agent header, as described under
  [User Agent](#user-agent). Must be printable ASCII with no leading or trailing
  spaces. The default, empty, sends the standard one.
- `work_path`: The directory YAFU and CADO-NFS run in, as described under
  [Working Directories](#working-directories). Default `work`.
- `yafu_ini_path`: The `yafu.ini` to use, which must exist if set. Default
  `null`, meaning the one next to the YAFU executable.

`--backend`, `--factoring-mode`, `--log-level`, `--max-job-duration` and
`--max-threads` override the settings of the same names for a single run.

## Concurrent Jobs

`factortool` works on up to `max_threads` numbers at once, each as a
single-threaded job, which gets through a batch faster than giving one number
every thread. When fewer numbers are left than CPUs, the final methods and
`yafu` mode use the spare CPUs as extra threads, and a job that would take too
long on one thread is given more, as described under [Long Jobs](#long-jobs).

In `standard` mode, trial factoring, which takes milliseconds, runs first on
each number in turn. Then each number goes through rho, P-1, ECM level by level,
and a final method, skipping the steps it doesn't need, as described under
[Choosing the Steps](#choosing-the-steps). Rho and P-1 run with fixed
parameters, whatever `yafu.ini` sets. Each step is a job of its own, and a
number goes on to its next step as soon as one ends, without waiting for the
rest of the batch, so CPUs are left idle only near the end of a batch. The
earliest step waiting starts first, and among numbers waiting at the same step,
the largest. The log notes when each step starts on its first number, with how
many numbers are left.

ECM always runs single-threaded, but a level of it estimated to take more than a
minute is divided into chunks of about a minute each. The first chunk takes the
level's place in the order above, and its job goes on to run the chunks still
waiting, one after another, so the number gets through the level at least as it
did on one CPU. The other chunks wait behind every other job, final methods
included, and run on CPUs nothing else wants, so a batch of one or two large
numbers still keeps every CPU busy during ECM, while other numbers' steps aren't
held up by it. The number goes on once the level's last chunk ends. The log
notes each level so divided, with its chunks and their curves, and each chunk is
recorded as a run of its own. When a chunk finds a factor, the chunks not yet
started are dropped, those running finish and count as work on the cofactor, and
the cofactor's ECM is chosen afresh. Each chunk's curves are saved as it ends,
so a level left unfinished by an interrupt, a time limit or an expiry resumes
with only the curves left to run, as does a cofactor of a factor ECM found
partway through a level, and the cost and chances of such a level are those of
the curves left. A level is divided only where `tune` or earlier runs give an
estimate of its cost at the size; one without, or estimated to take a minute or
less, runs as a single job. Should several chunks of a level fail at once, they
count as one failure toward the three in a row that end a run.

Up to `max_threads` YAFU NFS or CADO-NFS jobs may run at once, each needing its
own memory, so make sure the machine has enough for that many.

### Long Jobs

A final method's job (or in `yafu` mode, a number's) that would take longer than
the job limit on one thread is given more: the fewest CPUs on which it is
estimated to take no longer, or all of them if none would do. The job limit is
`max_job_duration` (or `--max-job-duration`), or by default ten minutes, which
`--target-duration` doesn't change, so that the analyzer sizes jobs as
`factortool` does. Raise it if you'd rather a batch of large numbers run each on
one thread side by side, which loses nothing to threading, however long the
batch takes. A job with a deadline, its assignment's expiry or
`--hard-time-limit`, is also given the CPUs on which even long runs of its
methods end before it, one after another.

A job's time comes from its method's cost at the size, as described under
[Choosing the Steps](#choosing-the-steps), and how the method scales with
threads there: a share of its time stays on one thread, assumed to be 10% until
runs on different numbers of threads near the size show it. A run on several
threads costs more CPU time than one on one, so where a final method needs them,
it is costed on them, and the method chosen, and the ECM before it, allow for
that. A method that has never run is given every CPU above 95 digits, where the
built-in policy turns to NFS and a single thread would take hours, and one
below. In `yafu` mode, the cost is that of `factortool`'s own runs in `yafu`
mode, as `tune` doesn't measure it, and with none, a number above 95 digits gets
every CPU too, so until its runs cover a size, such numbers are factored one at
a time.

A job needing more CPUs than are free waits for them, and starts ahead of every
other job as soon as they are, so that a long job never waits behind short ones
for ever: a job needing every CPU waits for every running job to end, and then
holds them all for as long as the job limit. Meanwhile, a job queued after it,
such as a chunk of ECM, a pretest, or another number's step or final method,
starts on the CPUs free if it is expected to end before the waiting job could
start. That is by estimate: a job that runs longer, say as a factor it finds
leaves a cofactor to work on, delays the waiting job by as much, and where a job
it waits for has no estimate, or runs past it, nothing starts meanwhile and the
CPUs that free up idle until there are enough. That costs throughput, so it
pays to `tune` up to the sizes you factor. A job holds any spare CPUs it would
otherwise have had, too. The log notes each number finished, or in `yafu` mode
factored, on more than one CPU.

A number whose final method is sure to take longer than the time left before its
assignment expires, even on every CPU, isn't finished, and the log says so: the
work would be thrown away. It is sure to only where at least three runs near the
size show that even a short run, spread perfectly over every CPU, would take
longer. That is checked once the number reaches its final method, as the steps
before may split it into composites that can be finished in time. Its assignment
is then given up, so that later runs don't resume it, and mersenne.ca hands it
out again once it expires.

A job's CPUs are sized for the final method it is to run, one explored in place
of the chosen one included. A method tried after that one fails, or the method
chosen where the exploration it was sized for could no longer be made, runs on
no more threads than it needs itself, up to those its job holds. The job limit
isn't among the settings the automatic batch size is measured apart for: after
it changes, the measurement follows within the hour.

## Choosing the Steps

In `standard` mode, each composite's next step is the one that completes it at
the lowest expected cost, counting the work any factor a step finds leaves,
until finishing it with a final method costs less. Trial factoring, rho, P-1
and ECM can each be skipped where they aren't worth their cost, and once a step
is skipped, it isn't run on that composite later.

A step's cost is the CPU time it holds, its wall time times its threads,
estimated at each size from the runs within five digits of it, nearer ones
counting more: those of [`tune`](#tuning) and those `factortool` itself made
alike, leaving out any that other work slowed down. So tune up to the sizes you
factor, and again after upgrading YAFU or CADO-NFS or moving to another CPU. How
a final method's cost changes with its threads is fitted from runs on different
numbers of threads near the size. A level of ECM costs YAFU's start-up and its
curves, each curve's cost estimated from the runs of ECM within five digits of
the size and within about four levels of its B1, however many curves they ran,
those of AVX-ECM and GMP-ECM apart, so a level with no runs of its own between
levels that have them is costed too, as are the curves AVX-ECM rounds a level up
to. A step with no cost near a size isn't weighed against the others: where the
built-in policy runs it, it is run, and otherwise it isn't. The built-in policy
runs every pretest, ECM to a third of the composite's digits, and finishes
composites of more than 95 digits with NFS, if a method of it is enabled, and
otherwise with SIQS. Where no final method has a
cost near a size, it decides every step. A cofactor a step may leave with no
final method's cost near its size is taken to cost what the nearest larger size
with one does, and where there is none, the built-in policy decides, rather than
take finishing that cofactor as free. The costs are read at the start of
each run, so new runs count from the next one.

A step's chance of finding a factor of each size comes from theory, with ECM's
curves adjusted by how often they found factors in `tune`'s runs. Composites a
backend hands out may already have been pretested elsewhere, as FactorDB's
often are, beyond any pretesting the backend reports, so how much each
backend's composites have had is fitted to what `factortool`'s work finds on
them, favouring the latest thousand or so. A composite whose cheap steps find
nothing is then taken as likelier pretested, and given less ECM. Set
`theoretical_chances` to use theory alone, as for composites no one has worked
on, which is also how a backend starts before it has any results.

A composite factor or cofactor that a split leaves keeps the work done on the
composite it came from, and goes on from there with the same choice of steps,
even when a final method left it. How much pretesting it may have had elsewhere
is its parent's, less what the factor found rules out.

## Final Factoring Methods

In `standard` mode, once an appropriate amount of ECM is done, each remaining
composite is finished with one of three methods:

- SIQS, via YAFU, for composites of any size.
- YAFU's built-in NFS, if `use_nfs_yafu` is `true`, for composites of at least
  85 digits. Configure YAFU via the `yafu.ini` configuration file, and make sure
  `nfs()` works in YAFU, including its GGNFS sievers (`ggnfs_dir`). A run in
  which YAFU doesn't run its own NFS counts as a failure of YAFU rather than
  being recorded as NFS, so three in a row end the run with status 4: YAFU runs
  SIQS instead without the sievers or when built without NFS, and runs CADO-NFS
  with msieve if `yafu.ini` sets `cadoMsieve`. `yafu.ini` mustn't silence YAFU
  (`silent`, or a negative `v`), as YAFU then doesn't report whether it ran NFS.
- CADO-NFS, if `use_nfs_cado` is `true`, for composites of at least 57 digits.

Among the eligible methods, `factortool` picks the one with the lowest estimated
cost for the composite's size. If it fails, another is tried if it is estimated
to cost at most twice as much, or, with no cost near the size, if the built-in
policy would choose it; otherwise the number is set aside. Another method may
be run in place of the cheapest to measure its cost, as described next.

## Exploring Costs

`factortool` needs no tuning to run: every run it makes counts towards the costs
the steps are chosen from, which are read again at the start of each run. It
also measures some of what its sizes still lack itself, as real work that may
still find factors. At the start of a batch, the sizes of its composites are
assessed as [`tune`](#tuning) assesses its range, at its default precision of
10%. Where a size isn't settled, a composite of that size that is to be finished
may run:

- another final method in place of the cheapest, where that method may be the
  cheapest but its cost is uncertain there, or it has never run at all and a
  first run there is short, by the rule `tune` follows; or
- the next level of ECM beyond those chosen for a composite of its size, once it
  has had them, where that level's cost is uncertain.

Each is valued by how much it brings the batch's sizes closer to being settled
per second of CPU time it costs beyond the work chosen: a final method's cost
less the cheapest's, or a level of ECM's cost. A final method with no cost near
the size is charged the most it plausibly costs, ten times its rough or
projected cost, as that may be far too low, and is run at most once at a size in
a batch. The most valuable is run, and counts as made for the rest of the batch
once it succeeds, so the same thing is valued less each time it is run, and not
at all once its sizes are settled. One that fails isn't counted, and its method
isn't explored again in that batch. So a method goes on being explored at a size
for as long as its cost there is uncertain, even once it has runs nearby.

On average across batches, what is charged for exploring is at most
`explore_share` (5% by default) of what the batch's composites would cost if
their steps before the final method all found nothing. Within a batch, a
measurement charged more than what is left of that is still made with a chance
of what is left over its charge, so that small batches explore in proportion.
The first time a batch explores a final method with no cost near the size, it
may also go over, so that a method that has never run gets measured, unless that
method's recent runs near the size failed or were slowed by other work. A
final method is never explored where it is expected to cost more than twice the
cheapest, nor where it may not end before the number's assignment expires or
`--hard-time-limit`, judged on the CPUs its job would get, nor in a job already
holding fewer CPUs than it needs. The log says why each exploration is run.
`yafu` mode chooses nothing, so it explores nothing.

When the batch's sizes aren't settled, the log says so once, with what they lack
and the `tune` command that would measure it, at sizes of 20 digits and up
(`--plan` shows how long it would take). `tune` is still needed for what real
work can't measure, such as YAFU's start-up, the efficiency of ECM's curves and
how a final method scales with threads, for sizes ahead of those you factor, and
to measure them quickly.

## Backends

The `backend` setting in config.json selects the source of composite numbers and
where factors are submitted.

- `factordb`: fetches composites from FactorDB and submits factors back there,
  using its [JSON-RPC API](https://factordb.com/api.php). Set
  `factordb_api_token` to submit as your account (and be credited for factors);
  otherwise, results are submitted anonymously. You can get your API token by
  signing in and clicking your username in the upper right to access your
  account page.

  By default, each fetch is a random sample of the composites with the fewest
  digits within `--min-digits` and `--max-digits`, so that users working on the
  same range rarely get the same numbers. FactorDB samples one digit count at a
  time, so when the smallest has fewer composites than the batch needs, all of
  them are taken and the rest are sampled from the next digit count that has
  any. Users working on a size with only a few composites left can still get the
  same ones. `--sequential` fetches the smallest composites instead, and
  `--skip-count` skips some of those.
- `mersenne_ca`: fetches assigned composites from the [mersenne.ca Aliquot
  composite service](https://www.mersenne.ca/aliquot/?compositelist=1) and
  submits results through that service. Set `gimps_login` to your GIMPS
  username. `--max-digits` is required, and `--skip-count` and `--sequential`
  are not supported (or needed to avoid conflict). Most of its composites have
  had ECM run on them before they are assigned, and the service reports how
  much, as a t-level. `factortool` doesn't repeat that work: in `yafu` mode it
  passes the t-level to YAFU as `-work`, and in `standard` mode it skips the ECM
  levels whose B1 is no higher than the t-level's, along with trial factoring,
  rho and P-1, which the service's YAFU pretest runs first, and counts the
  t-level as work that found nothing when choosing the steps that follow.

For `factordb`, partial factorizations are submitted if a run ends after finding
one or more factors.

For `mersenne_ca`, only complete factorizations are submitted. Assignments are
saved in the state directory, along with the factors found and, in `standard`
mode, the methods already run on each remaining composite (trial factoring, rho,
P-1, and the ECM curves run with their B1 and, where YAFU reports it, B2), so a
later run resumes them without repeating that work. A run in `yafu` mode leaves
YAFU to choose its own methods, but keeps the saved progress for a later
`standard` run. Work continues on an assignment until it expires, an hour after
it was fetched. Once it has expired, it is dropped, and any factors found for it
are recorded only with the runs that found them in the state database.

## Unsent Results

Every result is recorded in the state directory as soon as it is ready to
submit, and removed once the backend has accepted or rejected it. Whatever is
left when `factortool` exits is submitted at the start of the next run with the
same backend. Unsent results do not change the exit status, unless the backend
refused them as described below.

If the backend refuses a submission request outright (for example, with HTTP
403), the results in it are kept for the next run rather than treated as
rejected. As the cause, most likely a ban or a bad token, would affect every
later request as well, nothing further is submitted or fetched during the run,
and `factortool` exits with status 5 once the current batch ends. Work returned
by a fetch that was already under way is not factored, but any assignments it
took are kept for the next run.

A result that still has not been submitted is eventually discarded: after 30
days for `factordb`, or when its assignment expires for `mersenne_ca`. Rate
limits are respected across runs.

## User Agent

Requests carry a User-Agent header naming the tool, its version, the project URL
and the configured account for the selected backend. For example:

```text
factortool/0.1.0 (Username; +https://github.com/aexoden/factortool)
```

Set `user_agent` in config.json to replace the value entirely if you would
rather send something else.

## Working Directories

`factortool` runs each YAFU and CADO-NFS invocation in a separate temporary
directory under `work_path`, preventing their working files from interfering
with other runs. CADO-NFS is pointed at its directory with `--workdir` instead
of allowing it to create its own under the system temporary directory. A
directory is removed once its run ends, and any left behind by a run that was
killed outright are removed when the next run starts.

`work_path` belongs to factortool, and nothing else should be kept in it, though
`factortool` will only remove directories it created itself.

For YAFU, a `yafu.ini` is copied into each working directory and relative tool
paths are adjusted automatically. By default, factortool uses the `yafu.ini`
next to the YAFU binary; set `yafu_ini_path` to use a different file.

## Notes

I suspect using YAFU directly is faster, though I have not done an
apples-to-apples test. The `standard` mode is left in both for fun and as a
historical curiosity.

## Analyzer

The analyzer shows how `factortool` chooses the steps for a composite of one
size, from the same costs and chances, as described under [Choosing the
Steps](#choosing-the-steps):

```sh
uv run analyzer --digits 90
```

For a composite fresh from the backend whose steps each find nothing, it shows
each step's cost, how many runs near the size the cost comes from (or none), its
chance of finding a factor at that point, and whether it is run or skipped, up
to the first step skipped after the last one run. A step run with no cost near
the size is shown as run by the built-in policy. It then shows each final
method's cost and the range one run's cost lies in 95% of the time, on the
threads the job limit gives it, the threads and how long a run takes on them
(shown, with the limit, as described under [Long Jobs](#long-jobs), and for a
method with no cost, the threads it would get), and whether it is selected,
explored (with why), eligible or not used, what production explores at the size
and why, or why nothing, the expected cost of completing the composite, and the
pretesting elsewhere and the efficiency of ECM's curves that the chances were
fitted with. Its costs are complete factorizations, so they can be compared with
YAFU's own in `yafu` mode, which it shows too where it has runs near the size.
It reads the same configuration file and state, without changing the state, and
accepts `--config-path`, `--log-level` and `--max-job-duration` as `factortool`
does (and the same job limit), and `--backend` to analyze another backend's
composites, whose pretesting is fitted apart, without needing that backend's
settings. `--pretest-ratio` analyzes a composite the backend reports had ECM run
on it to that share of its digits as a t-level, as mersenne.ca reports for most
of its composites (0.31 is YAFU's default), with its steps from the first that
the reported pretest leaves.

## Thread Benchmark

`benchmark-threads` measures how best to divide a number of CPUs between ECM,
SIQS, YAFU NFS or CADO-NFS jobs: one job given every CPU, or several jobs at
once, each given a share:

```sh
taskset -c 0-3 uv run benchmark-threads --methods siqs --digits 70,80
```

For each number of CPUs in `--cpus` (by default, the number the process may
use), it times every layout that keeps them all busy: for 4 CPUs, 4 jobs of 1
thread, 2 jobs of 2 threads and 1 job of 4 threads. A number larger than the
CPUs available is refused. The CPUs counted are logical ones, and the operating
system decides which a job runs on, so pinning the benchmark with `taskset` to
CPUs kept otherwise idle gives steadier timings. On a machine with simultaneous
multithreading, choosing one logical CPU of each physical core (which `lscpu -e`
lists) measures the cores alone. By default it times SIQS (`--methods` takes any
of `siqs`, `nfs_yafu`, `nfs_cado` and `ecm`). `--digits` is required. YAFU NFS
needs at least 85 digits and CADO-NFS at least 57, and CADO-NFS must be
configured with `cado_nfs_path` and `use_nfs_cado`. A run of YAFU NFS in which
YAFU doesn't run its own NFS, as when it can't find its GGNFS sievers, counts as
a failure of YAFU, as it does for `factortool`, so three in a row end the
benchmark.

ECM is timed at each t-level in `--ecm-levels` (required with `ecm`, and like
`--curves` given only with it), running a fixed number of curves on each
composite with the B1 `factortool` uses at that level, rather than the level's
own number of curves:

```sh
taskset -c 0-3 uv run benchmark-threads --methods ecm --ecm-levels 25,30 --digits 90
```

`--curves` sets the curves a composite, by default 8 times the number of CPUs,
and must be a multiple of each number of CPUs, so that every thread runs as
many. YAFU's AVX-ECM runs 8 curves at once on each thread, rounding up a count
that isn't a multiple, which would give some layouts more work than others, so
each run's curves are checked against YAFU's output and a run that differs
fails, leaving its layout's round for the next run. As YAFU itself worked, such
failures don't end the benchmark as repeated tool failures do. With AVX-ECM,
`--curves` must then be a multiple of 8 times each number of CPUs, as the
default is. The composites' factors must be at least 10 digits larger than the
level, so that ECM is unlikely to find one and stop early: a t-level of L needs
composites of at least 2 × (L + 10) digits. Should it find a factor anyway, that
run fails in the same way.

Each number of CPUs is timed for `--rounds` rounds (3 by default). A round is a
set of `--composites` balanced semiprimes (twice the CPUs by default, and a
multiple of each number of CPUs, so that every job gets as many), generated from
`--seed` (0 by default), and every layout factors the same ones, so that the
layouts are compared on equal work. The layouts of a round are timed one after
another, in the opposite order in every other round and rotated every two
rounds, so that a change in the machine's load falls on all of them alike. A
layout's jobs each take the next of the round's composites as they finish the
last, as a long batch would. If one fails, the others are abandoned. The tools
are run with the options `factortool` uses, but aren't recorded as runs, so they
don't count towards the costs the steps are chosen from.

Every layout's round is kept as soon as it finishes in `benchmark/threads.json`
under `state_path`, or in the file given with `--results-path`, and one already
there is not timed again, so a large set of measurements can be made over
several runs, and repeating a run only reports on it. Raising `--rounds` later
times only the new rounds. Rounds are told apart by the CPUs available (on
Linux, which ones; elsewhere, how many), so a run under a different `taskset`
restriction times its layouts again, and the report gives it its own table. A
layout's round on which a tool fails is left for the next run, and the log says
how many were.

The report has a table for each method, digit count and number of CPUs asked
for, and for ECM each t-level and number of curves, combining the rounds of
every seed, with a row for each layout measured. It summarizes only the rounds
every layout has measured, so that each row is of the same composites, and says
how many it left out. Each row gives:

- the rounds measured,
- the time a round took per composite in it (the inverse of the throughput),
- the relative standard deviation of the round times, which includes the
  differences between the rounds' composites,
- how busy the jobs were: the share of the round for which they had a composite
  to factor, which falls short of 100% when some jobs finish their last
  composite while others are still working,
- the throughput compared with a single job given every CPU (`Round`), as the
  geometric mean over the rounds, with the lowest and highest of them. As both
  factored the same composites, ranges that stay on one side of 1.00 over
  several rounds suggest a real difference, and ranges straddling it call for
  more rounds.
- the same comparison over the time the jobs were busy (the second `Busy` and
  `Range`), leaving out the wait for the last job of a round. A long batch,
  whose jobs rarely run out of work, would come closer to this figure.

The benchmark works in `benchmark` under `work_path`, and locks only that
directory, so it can run alongside `factortool`, though the two then compete for
the CPUs and distort the timings. Interrupts work much as they do for
`factortool`: the first lets the current layout finish its round, the second
lets it finish only the composites it has started, leaving its round for the
next run, and the third abandons those too.

## Tuning

`tune` measures how long each step of `standard` mode takes over a range of
sizes, which the steps are chosen from, as described under [Choosing the
Steps](#choosing-the-steps):

```sh
taskset -c 12-15 uv run tune --max-digits 100
```

It factors generated balanced semiprimes with the tools and options `factortool`
uses, on `max_threads` CPUs (or `--max-threads`), until the expected cost of
factoring a composite of each size from 20 digits (or `--min-digits`) to
`--max-digits` is known to within 10% (or `--precision`, a percentage) at 95%
confidence. `--min-digits` and `--max-digits` may be the same, to tune a single
size. `--methods` limits the methods run (by default every one the configuration
enables), and `--time-limit` stops it starting runs after that many seconds.

What counts is a size's expected cost, not each step's: a step's uncertainty
counts in proportion to its share of what factoring a composite of that size is
expected to cost, as the steps are currently chosen there. So the final method
and the ECM levels near where ECM stops are measured closely, while trial
factoring, rho, P-1 and the lowest ECM levels, which cost little, need only a
run or two near each size, though every step that is run at a size needs a run
within a few digits of it. The next level of ECM beyond those run, and every
final method that may be the cheapest, count too, as either could change the
choice. A step's runs inform its cost only within a few digits of them, so
measuring some sizes leaves the others as they were, and a range already tuned
needs no runs when tuned again, or when a range inside it is.

A step that finds a factor leaves a smaller cofactor, whose steps are chosen from
the costs at its own size, so even composites of a few sizes leave cofactors of
any smaller size. The small sizes cost little to tune, which is why the range
starts at 20 digits by default. Tuning measures only the sizes in its range, so
a cofactor smaller than `--min-digits` is costed from the runs there are near
its size, or failing those, as at the smallest size measured, and with no costs
at all, by the built-in policy. Raising `--min-digits` is worth it only to skip
sizes that are costly to tune and that few of your composites' cofactors reach,
such as those from about 90 digits up to the composites you factor, when they
are large and already well pretested.

Each run is chosen to bring the sizes closest to that target per second of CPU
time it is expected to take. That measures the smallest sizes first, which cost
least, and moves up, so that tuning stopped early is complete for a smaller
range. Every step is first run once where it is cheapest.

Whether a final method may be the cheapest is decided only from its own runs,
never from a guess at its cost. A final method with no runs is first run at the
smallest size in the range where it is eligible, as long as that first run is
short: no more than a third of `max_job_duration` (ten minutes by default) by a
rough built-in guess at its time, or no more than twice what another final
method measured there costs. Where it isn't short, it is first run at the
smallest size where it is, and where it is nowhere in the range, it isn't run,
and the report says so with how long a first run would take: tune smaller sizes
first. A final method with runs at only one size is then run once more, five
digits above them (or at the top of the range, if nearer), or failing that at
the nearest size between where such a run is short, to measure how its cost
grows; where its only runs are above the range, the report says its growth is
assumed. After that, a final method is run only where it is expected to cost no
more than twice the cheapest and the uncertainty in the two costs leaves it
possibly cheaper, and so through where it becomes the cheapest.
`factortool` explores a final method with no runs in production by the same
rule. A final method runs on the threads `factortool` would give it at that size
(the fewest on which it takes no longer than `max_job_duration` with the
configuration's `max_threads`), up to the CPUs tuning has, and where that number
of threads changes from one size to the next, one composite is run on both, to
measure how the method scales there. Everything else runs on one CPU, each run
on a CPU of its own. Where `factortool` would give a final method more threads
than tuning has, its cost is measured on tuning's, and how it scales beyond them
is assumed, which the report and `--plan` say; tune on as many CPUs as
`factortool` uses to measure it.

Every run's time is predicted before it starts, from the runs already made, and
one expected to take more than a few minutes is logged with its estimate as it
starts. No run is started that is expected to end after `--time-limit`. The
first run of a step, which has no runs to predict it from, is predicted from a
rough built-in guess at its cost, allowing it three times that. A cost that runs
don't narrow, after several in a row aimed at it, is given up on rather than run
for ever, and where that keeps a size from settling, the report says so. Running
`tune` again tries it again. No one run is repeated more often between refits of
the costs than its own size needs, however cheap it is.

Rho, P-1 and ECM stop once they find a factor, and a run that stops early doesn't
measure the step's cost. At the smallest sizes these steps find a balanced
semiprime's factor nearly every time, so a run there is valued by its chance of
going in full: at first by theory's chance of the step finding such a factor,
and then by how often its runs at and near that size did. Where its runs there
mostly found the factor, the step isn't measured there or below: the composite's
factor is within its reach there, so its cost run in full doesn't matter, and
`factortool` costs it there, at any size below, as at the smallest size where its
runs went in full, if that is within 15 digits.

`factortool` runs a level of ECM as all its curves at once, or where they would
take more than a minute, in parts of about a minute, while `tune` measures ECM
in batches of at most eight curves, and the cost of the larger runs is
extrapolated from those. Once no other run is needed, `tune` checks that: it
runs one level as `factortool` would, all its curves or its first part, in each
range of B1 a level's estimate is drawn from (about five levels of the
schedule), from the highest level the sizes' plans run down, and each at the
largest size whose plan runs it. Only a level `factortool` runs as more curves
than a batch, and whose run there is less likely than not to find the factor,
is checked, and only once the batches give it an estimate at that
size. Each check is logged as it ends, its cost beside the estimate from the
runs before it and the interval 95% of runs lie in, and warned of where it lies
outside that: ECM's costs near that level, extrapolated from the batches, may
then be off by about as much. The report at the end lists the checks made at
the sizes tuned: each level, its B1, size and curves, the estimate from every
run but the checks (tuning's batches and any of `factortool`'s own runs, so
that a check is judged by what those predict) with the interval 95% of runs lie
in, the check's own cost, their ratio, and whether it lies within the interval.
About 1 check in 20 lies outside its interval by chance, so one that does may
mean nothing, or that `factortool`'s costs of the levels of ECM near it are off
by about its ratio; several outside on the same side of their estimates more
likely mean the latter. A check counts among ECM's runs like any other, but
doesn't settle a size or keep one from settling. One that finds the factor
checks nothing, and is made again on another composite. `--methods` without
`ecm` makes none, and `--time-limit` applies to them as to any run.

`--plan` lists the runs tuning would make, checks included, in order, with each
one's predicted time and the total, and makes none. It is a forecast from the
costs measured so far: each run changes them, and with them the runs that
follow, so the runs actually made differ, and the forecast of a range not yet
tuned is rough. It can't foresee runs changing which final methods may be the
cheapest, so where one has no runs near a size, it may list several times more
runs than are made, or several times fewer.

Tuning ends with a table giving, for each size, the pretests chosen for a fresh
composite, the highest level of ECM, the final method and its threads, the
expected cost in seconds of a CPU and how closely it is known, then a line
summarizing the final method chosen by range of sizes and the threads
`factortool` gives it there. A size is settled once every step that matters to
its expected cost is measured closely enough near it, and `factortool` chooses
each of its steps from those costs, none by the built-in policy for want of one.
A step with no runs near a size whose share of the cost could move it by less
than a tenth of the precision doesn't keep it from settling. Where every size is
settled, the report says so and nothing more.

Where a size isn't settled, its row ends with the one reason that matters most,
in a few words (such as `SIQS not measured` or `SIQS ±245%`, with `(+2)` if
there are more). On a terminal, a reason too long for its width is given more
shortly, or as `see below`; when the output isn't a terminal, it is given in
full. A size whose cost is `built-in` is planned by the built-in policy. Below
the table, each reason is explained once for all the sizes it affects: what
keeps them from settling, what that means for `factortool`'s plan there, and
what to do about it, where something is sure to help. What it means is one of:

- the built-in policy, not measured costs, decides there, for want of a step's
  cost: a step with no runs near the size, one `--methods` leaves out, a final
  method whose first run would take too long in the range, a step whose runs
  there nearly always find the factor and stop early, a level of ECM
  `factortool` plans with other ECM engines than tuning's runs used, a step
  whose runs gave no usable measurement before tuning stopped making them, or a
  factor found leaving a cofactor whose size has no final method's cost (tune
  smaller sizes);
- a final method with no runs near the size, which `factortool` won't choose
  there, as it can't compare its cost (with `explore_share` above 0 it may run
  it now and then to measure it);
- the next level of ECM with no runs near the size, before which `factortool`
  stops ECM there;
- the expected cost is known less closely than `--precision` asks, and where the
  plan is from measured costs, it may not pick the cheaper of two choices that
  cost about the same: a step needing more runs, or one whose runs didn't narrow
  it, so tuning stopped making them (running `tune` again tries again but may
  not help; otherwise accept it, or ask for less with `--precision`).

Where `--time-limit` stopped tuning before the runs some sizes need, the report
says so once: run `tune` again to carry on, or with a longer limit. Where a tool
failed, it says that instead. A final method whose first run is too long is to
be tuned from smaller sizes first where it is eligible below the size named;
where it isn't, only a larger `max_job_duration` may let `tune` make it. A final
method enabled in the configuration but left out with `--methods`, with no runs
where it is eligible, is named at the end, as `factortool` can't weigh it
against the others there. Where only steps left out with `--methods` keep the
sizes from settling, the table lists them as left out, and the report says every
size is settled but for those.

Time lost to other work slows the runs, and only those slowed down a lot are
left out of the costs, so tune on the CPUs `factortool` uses, with as little
else running as you can manage. On a CPU whose
cores differ, such as one with performance and efficiency cores or with cache on
only some, tune on the cores `factortool` uses. A warning that a run spent less
than 80% of its time on a CPU means other work may be competing for the CPUs,
and the run is left out of the costs. Only runs of at least a second are
checked, as starting and ending the tool takes a few milliseconds off the CPU
however little else is running, too much of a shorter run's time to tell.

The runs are recorded in the state database as tuning runs, so running `tune`
again carries on where it left off. They count only on the same CPU model with
the same versions of YAFU and CADO-NFS, so tuning starts afresh after an upgrade
or on another machine. `tune` therefore needs YAFU's version, which it can't get
if `yafu.ini` silences YAFU.

Tuning sizes that NFS factors takes a long time, as the final methods there take
minutes a run, and need several runs every few digits. A `--precision` of 5
needs about four times as many, and chooses between SIQS and NFS little better,
as their time varies by 10–20% between numbers of the same size.

`tune` works in `tune` under `work_path`, and locks only that directory, so it
can run alongside `factortool` on other CPUs. Interrupts work as for the thread
benchmark: the first stops new runs from starting, and the third abandons those
running. Several NFS jobs may run at once, each needing its own memory.

## Exit Statuses

`factortool` exits with one of the following statuses:

- 0: The run completed, including a run that ended due to reaching the time
  limit
- 1: An unexpected error, reported with a traceback
- 2: Invalid arguments or configuration, or state or working directories that
  can't be used
- 3: Another instance is using the state or working directory
- 4: YAFU or CADO-NFS failed repeatedly
- 5: The backend refused a request with a permanent HTTP error
- 6: Error saving state or during shutdown
- 130: Interrupted (any interrupt level) or asked to end by a signal

The analyzer exits with status 2 for invalid arguments, configuration or a state
database it can't read, and with status 1 if no step has tuning or production
runs near the requested digit count.

The thread benchmark uses the same statuses as `factortool` where they apply: 0,
1, 2 (including a results file it can't read), 3 (another benchmark is running),
4, 6 (a measurement could not be saved) and 130.

`tune` does too: 0 (including stopping at its time limit), 1, 2 (including a
YAFU whose version is unknown), 3 (another `tune` is running), 4 (including a
CADO-NFS whose revision can't be read), 6 (the state database couldn't be read
or written) and 130.

## Development

Install [prek](https://prek.j178.dev/installation/), then the hooks:

```sh
prek install
```

Python uses [uv](https://docs.astral.sh/uv/), which installs the Python version
pinned in `.python-version`. `AGENTS.md` describes the commands, conventions and
architecture in more detail.

## License

Licensed under the MIT license ([LICENSE](LICENSE) or
<https://opensource.org/licenses/MIT>).
