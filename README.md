# factortool

`factortool` fetches composite numbers from FactorDB or the mersenne.ca Aliquot
composite service, factors them, and submits the factors back. It works in one
of two modes:

- `standard` (the default) runs trial factoring, rho, P-1, ECM and a final
  method (SIQS, YAFU's NFS or CADO-NFS) itself, choosing each step by its
  measured cost and chance of finding a factor.
- `yafu` runs YAFU's `factor()` on each number.

Each invocation works one batch of numbers and exits, to be run in a loop, or
with `--continuous` keeps going by itself. `tune` measures the steps' costs
ahead of time, and `analyzer` shows the steps chosen for a size.

Version numbers follow Semantic Versioning and cover the command line options,
the settings, the exit statuses and the state files. `CHANGELOG.md` marks the
changes that break any of them and says how to upgrade.

## Platform Support

`factortool` runs on Linux, macOS and Windows, and CI tests it on each.

## Setup

1. Install [YAFU](https://github.com/bbuhrow/yafu), and for NFS on larger
   numbers either configure YAFU's NFS or install
   [CADO-NFS](https://gitlab.inria.fr/cado-nfs/cado-nfs).
2. Install [uv](https://docs.astral.sh/uv/). It runs the commands below
   (`uv run factortool`, `uv run tune`, `uv run analyzer`) from a clone of this
   repository.
3. Copy `config.dist.json` to `config.json` and set at least `backend`,
   `max_threads` and `yafu_path`, as described under [Settings](#settings).
4. In `standard` mode, run [`tune`](#tuning) up to the sizes you will factor. It
   isn't required, but until the costs are measured, `factortool` follows a
   built-in policy and leaves CPUs idle waiting for large jobs.

## Running

`factortool` exits with status 0 only when it is safe to start the next run, so
run it in a loop such as:

```sh
while uv run factortool --min-digits 60 --max-digits 120; do
    sleep 1
done
```

With `--continuous`, a run instead fetches more numbers before the CPUs come
free, taking a CPU for its own work but not while it waits on the backend, so
that they aren't left idle or shared out among the last numbers as each batch
ends. It refits its costs from the runs recorded every hour, so `tune` can run
beside it on other CPUs without a restart. It stops only when interrupted, at
its time limit or on an error, so keep it in the loop above to have it started
again after its time limit.

To pin it and the tools it runs to certain CPUs, prefix the command with
something like `taskset -c 12-15`.

Options (`--help` lists them too):

- `--config-path`: The configuration file. Default `config.json`.
- `--backend`, `--factoring-mode`, `--job-order`, `--log-level`,
  `--max-threads`, `--max-job-duration`: Override the setting of the same name
  for this run.
- `--min-digits`, `--max-digits`: The sizes of composites to fetch.
  `--max-digits` is required on `mersenne_ca`.
- `--batch-size`: How many composites to fetch. The default, 0, sizes each batch
  to take about `--target-duration` seconds (default 600). A continuous run
  instead fetches about a minute's work at a time, at least two composites a
  CPU, and holds no more than that duration's work while that keeps every CPU
  busy, so that each composite is back within about it; a size given is each
  fetch's. The automatic size starts small and grows over several runs, or in
  `standard` mode with measured costs, starts from them, and is learned
  separately for each backend, mode, thread count, digit range, skip count and
  fetch order. On `mersenne_ca` a batch is sized for at most half an
  assignment's hour.
- `--continuous`: Keep fetching numbers before the CPUs come free, rather than
  working one batch.
- `--time-limit`: Seconds after which no new factorizations start; the run ends
  once those running finish. By default, a `factordb` run with an automatic
  batch size is limited to twice the target duration, and others, continuous
  ones included, aren't. A continuous run's limits count from its start.
- `--hard-time-limit`: Seconds after which running factorizations are abandoned.
  It kills a slow factorization too, so set it to suit the largest numbers you
  work on. A continuous `factordb` run ends at it, so run it in a loop that
  starts it again. Apart from it, any run of YAFU or CADO-NFS that uses ten
  times the CPU time its measured runs near its size suggest is killed as hung.
  Where none were measured (by `tune` or earlier runs on this CPU and these
  tools), the bound is fifty times a rough guess, which is loose: run `tune` for
  a tight one. In `standard` mode a hung run's composite is then finished with
  YAFU's `factor()`. A number on which that fails or is killed too, or whose run
  is killed in `yafu` mode, is left unfactored and its assignment given up.
- `--sequential`: On `factordb`, fetch the smallest composites rather than a
  random sample of the smallest size.
- `--skip-count`: On `factordb`, skip this many of the smallest composites, to
  avoid other users' work. Implies `--sequential`.
- `--no-new-work`: On `mersenne_ca`, finish the retained assignments without
  fetching more.
- `--dashboard`: Fill the terminal with what each CPU is running, the numbers in
  hand and factored, each method's runs, the results waiting to be sent and the
  latest factors found, with the latest log lines below. As it ends, the
  warnings and errors logged and the last lines of the log are printed again. It
  needs standard error to be a terminal.

Log messages go to standard error. `DEBUG` adds every tool invocation, HTTP
request and submitted factorization to `INFO`'s summary.

### Stopping

Press Ctrl-C. Each press stops it sooner, and any of them ends the loop above
(status 130):

1. Stops fetching; the numbers in hand finish as normal. Usually all that's
   needed.
2. Gives up the numbers in hand once each one's current step ends.
3. Kills the running tools. On systems other than Linux and Windows, this misses
   CADO-NFS's workers, which must then be killed by hand.
4. Exits at once, without saving or submitting anything further.

Short of the fourth, results in hand are saved and submitted before exiting, or
left for the next run if that can't be done promptly. SIGTERM, SIGHUP and, on
Windows, Ctrl-Break act as the third press.

## Settings

`config.json` is a JSON object. A setting left out takes its default from
`config.dist.json`. An unknown setting is an error, and a removed one's error
says what to use instead. Relative paths are taken from the directory
`factortool` runs in, not the one holding the configuration.

- `backend` (required): `factordb` or `mersenne_ca`, as described under
  [Backends](#backends).
- `max_threads` (required): The number of CPUs to use. `factortool` works on up
  to this many numbers at once.
- `yafu_path` (required): The YAFU executable.
- `yafu_ini_path`: The `yafu.ini` to use. Default: the one beside the YAFU
  executable.
- `factoring_mode`: `standard` (default) or `yafu`. In `yafu` mode, make sure
  YAFU's NFS works. In `standard` mode, rho and P-1 run with fixed bounds,
  whatever `yafu.ini` sets, but its options for YAFU's vectorized rho and P±1
  (`novecrho`, `novecppm1`, `vecppm1_stg2`, `vecppm1_fft`, `prefer_gmpecm`)
  apply.
- `job_order`: The order a run works on its numbers in. `largest` (default) and
  `smallest` start the largest or smallest numbers' work first, step by step.
  `depth` puts each number's work ahead of the next number's, smallest first; in
  `yafu` mode it is effectively `smallest`. On FactorDB, where others are
  likeliest to factor the smallest numbers first, `smallest` or `depth` may lose
  fewer to them.
- `use_nfs_yafu`: Whether YAFU's NFS may be a final method, for composites of 85
  digits and up. `nfs()` must work in YAFU, including its GGNFS sievers
  (`ggnfs_dir`), and `yafu.ini` mustn't silence YAFU (`silent`, or a negative
  `v`) or set `cadoMsieve`: a run in which YAFU doesn't run its own NFS, or
  can't be seen to, counts as a failure of YAFU. Default `false`.
- `use_nfs_cado`: Whether CADO-NFS may be a final method, for composites of 57
  digits and up. Default `false`.
- `cado_nfs_path`: The CADO-NFS script, `cado-nfs.py`. Required when
  `use_nfs_cado` is `true`, and when it is set, `use_nfs_cado` must be set too.
- `max_job_duration`: Seconds a final method's job (or in `yafu` mode, a
  number's) may take on one thread before it is given more CPUs. Default `null`,
  ten minutes. Raise it to have large numbers each run on one thread side by
  side, which loses nothing to threading however long the batch takes.
- `explore_share`: The share of a batch's expected CPU time, from 0 to 1, that
  may be spent running other methods or more ECM where their costs are still
  uncertain, to measure them. The log names the `tune` command that would
  measure them instead. Default 0.05.
- `theoretical_chances`: Whether to take each step's chance of finding a factor
  from theory alone, rather than fitting it to how much pretesting each
  backend's composites appear to have had elsewhere. Default `false`.
- `factordb_api_token`: Your FactorDB API token, from your account page (sign in
  and click your username), to be credited for results. Empty (the default)
  submits anonymously.
- `gimps_login`: Your GIMPS username. Required by `mersenne_ca`.
- `factordb_request_interval`, `mersenne_ca_request_interval`: The minimum
  seconds between the starts of requests to each service. Default 1.0.
- `user_agent`: A replacement User-Agent header. The default names `factortool`,
  its version, its URL and the backend's account setting.
- `log_level`: `TRACE`, `DEBUG`, `INFO` (default), `SUCCESS`, `WARNING`, `ERROR`
  or `CRITICAL`.
- `state_path`: The directory holding the state database `factortool.db`
  (results not yet submitted, assignments, measured costs and batch sizes, and
  the running session's numbers) and the lock that keeps a second instance out.
  Default `state`. Of the costs measured, it keeps every `tune` run but only the
  production runs still read: about the latest 1000 of each step at each size
  with each CPU and tool version run in the last 30 days. A `stats.json` there
  from earlier versions is unused and can be deleted.
- `work_path`: The directory the tools run in, each run in a temporary directory
  of its own. Default `work`. Keep nothing else in it.

Up to `max_threads` NFS jobs may run at once, in either mode and in `tune`, each
needing its own memory: at 110 digits about 0.4 GiB for YAFU's and 0.7 GiB for
CADO-NFS's, and at 120 about 0.5 and 1 GiB, a little more with more threads. Up
to 120 digits, allow 1 GiB for each CPU, and more above that, or jobs that run
out may fail often enough to end the run with status 4.

## Backends

- `factordb`: Fetches a random sample of the smallest composites in the digit
  range, so users on the same range rarely collide, except on a size with only a
  few composites left (`--sequential` and `--skip-count` change this). Partial
  factorizations are submitted too.
- `mersenne_ca`: Works assignments from the mersenne.ca Aliquot composite
  service. Each expires an hour after it is fetched; until then, a later run
  resumes it without repeating work. Only complete factorizations are submitted.

Results not submitted when a run ends are submitted at the start of the next run
with the same backend, and discarded after 30 days on `factordb`, or when the
assignment expires on `mersenne_ca`. A continuous run retries a result that
failed to submit each time it fetches more numbers. A `factordb_api_token`
FactorDB refuses ends the run with status 5 as it starts. If a backend refuses a
request outright later, as for a ban, `factortool` stops fetching and
submitting, keeps the results, and exits with status 5 once the numbers in hand
are done.

## Tuning

`tune` measures each step's cost over a range of sizes on generated semiprimes,
on `max_threads` CPUs, until each size's expected cost is known to `--precision`
(10% by default):

```sh
taskset -c 12-15 uv run tune --max-digits 100
```

- Tune from 20 digits (the default `--min-digits`) up to the largest composites
  you factor, as finding a factor leaves smaller cofactors.
- Tune again after upgrading YAFU or CADO-NFS, or on another CPU: runs count
  only on the same CPU model and tool versions. Builds of YAFU that report the
  same version count as one, so a YAFU rebuilt from its repository keeps the
  earlier build's runs, however its speed changed.
- Tune on the cores `factortool` uses, with as little else running as you can.
  Runs slowed by other work are warned about and left out.
- Tune on as many CPUs as `factortool` uses, or the scaling of final methods
  beyond them is assumed.
- Sizes NFS factors take a long time: minutes a run, several runs every few
  digits. A `--precision` of 5 takes about four times as many runs, yet chooses
  between SIQS and NFS little better, as their times vary by 10–20% between
  numbers of the same size.
- It can be stopped and run again, carrying on where it left off. The first
  Ctrl-C stops new runs from starting; the third abandons those running.
  `--time-limit` stops it starting runs after that many seconds, `--methods`
  limits the methods run, and `--plan` forecasts the runs and their time without
  making any.
- The log says what each CPU is running and how far tuning has come every five
  minutes. `--dashboard` shows it instead in a panel at the foot of the
  terminal, kept up to date: each CPU's run against its expected time, each
  size's progress, and a rough forecast of the time left.
- It runs in `tune` under `work_path` and can run alongside `factortool` on
  other CPUs. `yafu.ini` mustn't silence YAFU, as `tune` needs its version.

## Analyzer

`analyzer` shows how `standard` mode handles a composite of one size, from the
same configuration and state, without changing them: each step's cost, chance
and whether it runs, each final method's cost and threads, and what is explored
there.

```sh
uv run analyzer --digits 90
```

`--backend` analyzes another backend's composites, and `--pretest-ratio`
analyzes one the backend reports had ECM run on it to that share of its digits
(0.31 is YAFU's default).

## Exit Statuses

- 0: The run completed, including one ended by its time limit.
- 1: An unexpected error, reported with a traceback.
- 2: Invalid arguments, configuration or state data, or unusable state or
  working directories.
- 3: Another instance is using the state or working directory.
- 4: The same method failed three times in a row, counted across runs until it
  succeeds, so the tool's installation is likely broken.
- 5: The backend refused a request with a permanent HTTP error.
- 6: State couldn't be saved, or shutdown failed.
- 130: Interrupted.

`tune` uses the same statuses where they apply. The analyzer exits with 2 for
invalid input and 1 if it has no runs near the size.

## Development

Install [prek](https://prek.j178.dev/installation/) and run `prek install`.
`AGENTS.md` describes the conventions.

## License

Licensed under the MIT license ([LICENSE](LICENSE) or
<https://opensource.org/licenses/MIT>).
