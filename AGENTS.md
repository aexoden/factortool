# AGENTS.md

factortool fetches composite numbers from FactorDB or mersenne.ca, factors them
with YAFU (and optionally CADO-NFS), and submits the results. It runs one batch
per invocation, and its exit status (`exit_status.py`) tells a wrapping shell
loop whether it is safe to run again. `analyzer` and `tune` are its other two
commands (`pyproject.toml`). The project follows the
[norms standards](https://github.com/aexoden/norms/blob/main/STANDARDS.md); read
them for conventions not covered here. The link shows the latest standards,
which may be newer than the norms release `prek.toml` pins for its hooks: where
they differ, follow the standards at that release's tag.

This file holds only what the code doesn't show, or shows only after a long
read. Keep it that way: add what would otherwise cost an agent a mistake or a
long search, not a description of what the code does.

## Checks

Every check is a prek hook (`prek.toml`), and CI runs the same checks, the tests
and mypy on Linux, Windows and macOS. Run each once:

- While working, run only what the change touches, e.g.
  `uv run pytest tests/test_engine.py -k <name>`, or one hook as configured with
  `prek run <hook-id> --all-files`.
- `git commit` runs the hooks (after `prek install`, once per clone): those for
  file types on the staged files, and the Python checks, the full test suite and
  both type checkers included, on the whole tree. Don't run them separately
  first. After a failed commit, rerun only the failing hook with
  `prek run <hook-id> --all-files` until it passes, then commit again.
- To check without committing, or a commit made with hooks skipped (as in a
  rebase), run `prek run --all-files`.
- The hooks check formatting without fixing it, so run the formatters
  themselves: `uv run ruff format`, and, as nothing installs them,
  `uvx rumdl@<version> fmt` for Markdown and `uvx tombi@<version> format` for
  TOML, at the versions `prek.toml` pins for their hooks. rumdl reflows each
  paragraph to fill its lines; where it can't because a line would start with
  `1.`, reword it.
- Fix what a check reports rather than working around it. A deliberate departure
  from the standards is a waiver in `norms.toml`, with its reason. Don't add
  one, or weaken a tool's configuration, just to get a check passing: ask first.
  That includes a temporary allowance, for a finding too large to fix at once,
  which the standards' Temporary Allowances section describes. Fixing the
  finding removes the allowance and its `TODO.md` item together.
- Package managers refuse releases less than three days old. Don't work around
  it: Renovate proposes updates once they are old enough, and a security fix
  that can't wait follows the standards' Urgent Updates section.

Dependencies and Python are managed by uv; `uv sync --locked` installs them as
CI does.

## Code

- Both mypy and basedpyright must pass, and the code satisfies each: no `Any`,
  every class attribute annotated, `@override` on overrides, and unused call
  results discarded with `_ =`.
- Lint suppressions use Ruff's rule-name form with a reason, e.g.
  `# ruff: ignore[too-many-arguments] (reason)`.
- Docstrings use Google style, and also document exceptions that callees raise
  through a function.
- CI runs the tests on Linux, Windows and macOS. Signal handling, file locking,
  measuring and killing external processes differ between them: see
  `interrupt.py`, `lock.py`, `cpu_time.py`, the Windows job-object code in
  `tools.py`, and the Linux-only `reaper.py`.
- mypy checks only the current platform's side of a `sys.platform` check, and
  reports the code after a `return` under one as unreachable on that platform.
  Write such a split as `if`/`else`, with an `unnecessary-else-after-return`
  suppression, or assign in each branch and return once. Define what exists only
  on some platforms under such a check. Start a module that isn't imported on
  Windows, as `reaper.py` and its tests, with a top-level
  `assert sys.platform != "win32"`, past which mypy checks nothing there, and
  leave its tests out there (`collect_ignore` in `tests/conftest.py`). mypy
  checks the tests pytest skips, so one skipped on Windows nests its body under
  `if sys.platform != "win32":` as well. Check another platform with
  `uv run mypy --platform darwin .` (or `win32`). basedpyright checks every
  platform's side wherever it runs, but as if each platform had every other's
  functions, so only mypy catches a call to one missing on that platform.
- Settings are a closed set: an unknown key is an error, and a removed setting
  is rejected with a message saying what to do instead
  (`Config.reject_removed_settings`). `config.dist.json` holds the defaults.
- The database schema is a list of versions applied in turn (`SCHEMA` in
  `database.py`), so a change to it is a new version, never an edit of one.

## Commits and Documentation

- Commits follow Conventional Commits, with the types `prek.toml` allows.
  Subjects are lowercase imperative, ideally within 50 characters and never over
  72, e.g. `fix: retry FactorDB's transient 405 responses`. Wrap the body at 72,
  saying why the change was made, not what the code already shows. Dependency
  updates are `fix(deps)` for runtime dependencies and `chore(deps)` for the
  rest. Commits written with an AI agent carry a `Co-Authored-By` trailer naming
  it. Pull requests are squash-merged, so their titles follow the same rules.
- Notable changes get an entry under `[Unreleased]` in `CHANGELOG.md` in the
  same commit (Keep a Changelog). Write the section for its readers at release
  time, not as a commit log: say what changed for them and what they need to do,
  make changes that together make one difference one entry, and update or drop
  an entry still unreleased when a later change alters or reverts it.
  Refactoring and the project's own tests and CI get no entry. A breaking change
  (to the options, configuration, exit statuses or state files) starts its entry
  with `**Breaking:**` and says briefly how to upgrade, and its commit type
  carries `!`, as in `feat!: drop the <name> setting`.
- Releases, and catching up a changelog that lacks `[Unreleased]`, follow the
  standards' Changelog section.
- Source files start with SPDX headers in the form existing files use, with the
  year the file was created. Files that can't carry them, such as Markdown, are
  annotated in `REUSE.toml`, where later annotations give the year of files
  created after the first. The `reuse` hook checks only that headers exist.
- `README.md` is a quick reference for users, not a manual or design document.
  Add to it only what describes at a high level what the tool does, tells the
  user how to do something, or might change what they do: an option or setting
  and what it is for, a requirement, a trade-off, a status or behavior they must
  plan around. Leave out how the tool decides or works inside, however
  interesting, and anything the tool's own output or `--help` already tells them
  where they need it. If the only response a user could have to a sentence is
  "huh" or "that's nice", it doesn't belong. Prefer changing or removing a
  sentence over adding one. A change to the options, settings, exit statuses or
  state handling updates `README.md` in the same commit.
- `TODO.md` holds planned work. A change that finishes an entry updates or
  removes it in the same commit.
- Files the template rendered are updated with `uvx copier update`. Don't edit
  `.copier-answers.yml` by hand. Renovate's pull request for a new norms release
  only runs that command, so before it is merged, resolve any conflicts marked
  in the files, bring the lock files up to date, and follow the upgrade steps in
  the release notes, whether or not the checks pass.

## Architecture

The modules are under `src/factortool/`. What follows is what is expensive to
piece together from them.

- **Run flow** (`cli/main.py`): arguments → `load_config` with CLI overrides →
  validation → `lock_instance` → `run_session` → `run_batch`: `BatchController`
  sizes the batch toward `--target-duration`, `acquire_numbers` takes retained
  work then fetches, `start_exploring` attaches an `Explorer` in `standard`
  mode, then `FactorEngine.run`. Cleanup steps (`Cleanup.run`) are each
  attempted even if another fails, and `backend.close()` runs last, as it
  flushes pending submissions. With `--continuous`, the engine gets more numbers
  from `Refills`, its `NumberSource`, which `engine._Refills` asks as the pool's
  `jobs.Supply` once fewer chains are left than CPUs and the numbers expected to
  end while it refills, taking a CPU ahead of the queued items, as the helper
  process runs at idle priority and gets no CPU unless the run leaves one, and
  giving it back while it waits on the backend (`jobs.CpuHold`). Before CPUs run
  short, it refills only if `Refills.early` says the fetch would be full, as the
  numbers held are capped at a batch (`continuous_fetch_size`). Each refill does
  a batch's end-of-run accounting for the numbers ended since the last, leaves
  out the numbers still held, and refits the model and assesses its sizes in
  `refresh.py`'s helper process, never in the run's own. A number whose
  assignment expired isn't held, and mersenne.ca hands it back to the first to
  ask, often the run itself, as a new `Number` equal to the old, even to a fetch
  that began while the old was held. So the engine keeps expiry by object, not
  by value, as a refill compares what it fetched with what it held, and the
  backend leaves out an excluded number only while its assignment lasts.
- **Engine** (`engine.py`, `jobs.py`): `yafu` mode runs YAFU's `factor()` per
  number; `standard` mode trial factors each number, then runs each later step
  (rho, P-1, each ECM level, a final method) as a job in a `CpuPool` of
  `max_threads` CPUs, the next step queued as one ends. Long ECM levels are
  split into chunks that fill idle CPUs, or with `job_order` `depth` spread over
  CPUs ahead of later numbers' steps; final methods may hold several CPUs, and
  the pool backfills by estimated duration while one waits for them.
  `tests/test_job_order.py` compares job orders by simulation
  (`tests/simulation.py`): ordering by number size, largest first, before step
  was tried and rejected, as it delayed the smaller numbers of mixed batches.
- **Number** (`number.py`): runs the methods over one input's composites and
  reports progress through the `ResultSink` protocol, which backends implement,
  so that `number` doesn't import the backends. ECM chunks of one level run at
  once, so a number's factors and progress are guarded by its `_lock`.
- **Model** (`model.py`, `costs.py`, `scaling.py`, `pretesting.py`,
  `chances.py`): `FactoringModel` decides each composite's next step by expected
  cost, from costs fitted to the tuning and production runs recorded on the same
  CPU model and tool versions, and chances from theory fitted to each backend's
  outcomes. Where a cost is missing it defers to a built-in policy
  (`_default_decision`). Production, `analyzer` and `tune` must decide by the
  same rules, so put a rule in the model rather than in one of them. Trial
  factoring isn't a choice: a composite not yet trial factored runs it before
  any tool (`tf_due`), as YAFU's SIQS can loop forever on a product of small
  primes, so a new path to a tool must not bypass the model's decisions.
- **ECM levels** (`constants.py`, `progress.py`): each level is a t-level, and
  `ECM_CURVES` gives the curves that reach it alone. A composite's level is the
  t-level its recorded work and any reported t-level amount to, and a level runs
  only the curves left to reach its t-level (`curves_left`), so its real cost
  depends on what ran before: plans cost a level that follows another as the
  levels below run in turn leave it (`FactoringModel._ladder`). Anything that
  costs or sizes a level's run must use the curves it runs there, not
  `ECM_CURVES`.
- **Exploration** (`explore.py`): spends `explore_share` of a batch on runs that
  measure uncertain costs, valued as `tune`'s planner values its runs.
- **Tuning** (`tune/`): runs generated semiprimes as `CpuPool` jobs and records
  them as tuning runs. The planner and refits run in separate low-priority
  processes (`processes.start_worker`, `PlanSession`, `refit_pickled`) so that
  tune's heavy work never takes a CPU from a run it times; keep heavy work out
  of the main process, as a continuous run does too. Its status
  (`tune/status.py`) is kept from events the tuner gives (`Tuner._emit`), which
  `--dashboard` sends with the log to a process of its own that draws them
  (`tune/dashboard.py`).
- **Dashboards** (`display.py`): both commands' `--dashboard` run in such a
  process (`Display`), at the tools' normal priority, as a lower one starves it
  while they hold every CPU. It thus takes its CPU time from the runs, timed
  ones included, which is acceptable only as it is little: a frame costs about
  0.3 ms of CPU with 32 jobs at 200x60, and at most five a second (`watch`) a
  dashboard takes well under 1% of a CPU (0.2-0.6% measured for tune's, from
  idle to 50 runs ending a second). Keep a frame from rendering or writing what
  hasn't changed (`Memo`, `JobsTable`, `Screen`, `Foot`). Its queue carries the
  log lines and tune's events or factortool's running jobs (`live.JobFeed`, only
  while a dashboard is shown); the rest of what factortool's (`dashboard.py`)
  shows it reads from the database each second, read-only, so it must be there
  (`live.LiveState`) for as long as it is shown, as numbers factored are deleted
  once it no longer shows them (`retention.prune_factored_numbers`).
- **External tools** (`tools.py`): every YAFU and CADO-NFS run goes through
  `run_tool`, which tracks process trees so they can be killed, and enforces
  deadlines. `tool_failures` is a module-level singleton counting consecutive
  failures across runs (three raise `ToolError`, exit 4); `tests/conftest.py`
  resets it for every test. Every run is also held to a CPU-time limit
  (`tool_cpu_limit`), past which it is killed as having run away (`ToolRunaway`,
  not a `ToolFailure` and not counted in `tool_failures`), so a new call site
  sets one, from the model's `*_cpu_limit` methods or, in `tune`,
  `run_cpu_limit` (both by `runaway.py`). A tool left unlimited could stall for
  ever, as YAFU's SIQS did on a product of small primes. A composite a tool ran
  away on is marked (`CompositeProgress.rescue`, persisted) and finished by
  `factor()`, whose run is marked too (`runs.rescue`) and kept out of the costs
  and outcomes.
- **Backends** (`backends/`): `BaseBackend` implements fetching, resuming and a
  background submission thread; concrete backends mostly set class attributes.
  All HTTP goes through `http.HttpClient`.
- **State** (`database.py`): one SQLite database under `state_path`, shared by
  threads with one transaction at a time. A result is recorded as soon as it's
  ready and removed only once the backend accepts or rejects it. Production runs
  are pruned as a session starts and at each refit (`retention.py`): a
  composite's runs are deleted together once none is among the latest of its
  step and size with a CPU and tool version run in the last 30 days, read for
  trouble, fitted as an outcome or still in hand, and so are the numbers a
  session factored once its dashboard no longer shows them. A new reader of runs
  must need no more than that, or `prune_runs` must keep what it reads. Pages
  read in an index's order rather than the table's are slow on a compressing
  filesystem such as ZFS: check a new query over `runs` with
  `EXPLAIN QUERY PLAN`. A reader opens `transaction(write=False)`, which takes
  no lock, as the helper reads at idle priority and would otherwise hold up
  every writer while it does.
- **Interrupts** (`interrupt.py`): each signal escalates a level. Code checks
  `stop_fetching` and `stop_factoring`, and waits with `interrupts.wait` rather
  than sleeping.

## Tests

- `tests/helpers.py` provides `make_config` (a real validated `Config`),
  `make_number`, `ecm_run`, `state_database` and `fake_time`;
  `tests/conftest.py` provides a `database` fixture.
- Replace a module's `time` binding with `fake_time(...)` rather than patching
  the `time` module, which would affect every thread, pytest's included.
