# AGENTS.md

factortool fetches composite numbers from FactorDB or mersenne.ca, factors them
with external tools (YAFU, optionally CADO-NFS), and submits the results. The
project follows the [norms
standards](https://github.com/aexoden/norms/blob/main/STANDARDS.md), which the
`norms-verify` hook checks; read them for conventions not covered here.

## Commands

Python and dependencies are managed by uv (Python version pinned in
`.python-version`). These match the prek hooks (`prek.toml`) and CI:

```sh
prek install                               # once per clone: the pre-commit and commit-msg hooks
uv sync --locked                           # install the locked dependencies, as CI does
uv lock --check                            # uv.lock is in sync with pyproject.toml
uv run ruff format --check
uv run ruff check
uv run mypy .
uv run basedpyright
uv run pytest -n auto --cov=src/factortool --cov-report=term-missing
uv run pytest tests/test_engine.py -k <name>  # one file, or tests matching a name
prek run --all-files                       # every pre-commit hook, incl. reuse, markdownlint, norms
```

Both type checkers must pass, and the code is written to satisfy each: no `Any`,
every class attribute annotated, `@override` on overrides, and unused call
results discarded with `_ =`. Lint suppressions use Ruff's rule-name form, e.g.
`# ruff: ignore[too-many-arguments] (reason)`. Docstrings use Google style and
also document exceptions that callees raise through a function.

CI runs the tests on Linux, Windows and macOS: signal handling, file locking and
killing external processes are platform-specific (see `interrupt.py`, `lock.py`,
the Windows job-object code in `tools.py`, and the Linux-only `reaper.py`).

## Conventions

- Commits follow Conventional Commits (`feat`, `fix`, `perf`, `refactor`,
  `style`, `test`, `docs`, `build`, `ci`, `revert`, `chore`), enforced by the
  `commit-msg` hooks. Subjects are lowercase imperative, ideally within 50
  characters and never over 72, e.g. `fix: retry FactorDB's transient 405
  responses`. Wrap the body at 72. Commits written with an AI agent carry a
  `Co-Authored-By` trailer naming it.
- Notable changes get an entry under `[Unreleased]` in `CHANGELOG.md` in the
  same commit (Keep a Changelog). Write the section as if it were written at
  release time, for its readers rather than as a commit log: changes that
  together make one difference are one entry, and a change reverted before the
  release isn't mentioned, so remove its entry. An entry for a breaking change
  (to the options, configuration, exit statuses or state files) starts with
  `**Breaking:**` and says briefly how to upgrade, and its commit marks the type
  with `!`, as in `feat!: drop the <name> setting`.
- Source files start with SPDX headers giving the MIT license and the copyright
  holder with the year the file was created, in the form existing files use but
  with the current year for a new file. Files that can't carry them, such as
  Markdown, are annotated in `REUSE.toml`, whose later annotations give a year
  to files created after the first. The `reuse` hook checks that headers are
  present, not that the year is right.
- User-facing behavior (options, settings, exit statuses, state handling) is
  documented in `README.md`; keep it in step with behavior changes. `TODO.md`
  holds planned work. Do not include implementation details or other internal
  notes that would not change what a user does.
- Settings are a closed set: an unknown key is an error, and removed settings
  are rejected with a message saying what to do instead
  (`Config.reject_removed_settings`). `config.dist.json` holds the defaults.

## Architecture

factortool runs **one batch per invocation**; its exit status (`exit_status.py`)
tells a wrapping shell loop whether it is safe to run again.

**Run flow** (`cli/main.py`): parse args (click, with the shared options and
`parse_command` in `arguments.py`) → `load_config` with CLI overrides → validate
args and tools → `lock_instance` (filelock on state and work dirs) →
`run_session` (`open_state` opens the database, imports old state files and
loads the tool failure streaks; `record_session` starts the session the runs
belong to, and `load_model` builds the `FactoringModel` from the runs recorded)
→ `run_batch`. A batch: `BatchController` picks a size (adapted toward
`--target-duration`, persisted per backend/mode/threads/digit range/skip
count/fetch order; with no measurement yet, `seed_batch_size` sizes the first
batch in `standard` mode from `planner.unsplit_cost` at `--min-digits`, or
`--max-digits` on a backend that assigns work, where every part of it is
estimated near that size, using the model already loaded) →
`acquire_numbers` (retained work, then a fetch; a seeded batch on a backend
that doesn't assign work keeps, through `batch_fit`/`fit_seeded_batch`, only
the smallest numbers fetched whose costs at their sizes fit, the retained work
always kept and counted) →
`start_exploring` (in `standard` mode, `explore.explorer_for` assesses the sizes
of the batch's composites and attaches an `Explorer` to the model, logging once
what unsettled sizes lack; it costs about two seconds, nearly all of it the
model's own caches, which the batch would fill anyway) → `FactorEngine.run` →
cleanup steps through `Cleanup.run`, each attempted even if another fails (batch
measurement, tool state, and reporting runs that couldn't be recorded).
`backend.close()` runs last, as it flushes pending submissions.

**Engine** (`engine.py`): two modes. `yafu` runs YAFU's `factor()` on each
number. `standard` trial factors each number in turn (pure Python, so not
concurrently), then takes each through `STEPS`: rho → P-1 → each ECM level → a
final method (SIQS, YAFU NFS or CADO-NFS). A step is needed by a number while
the model chooses it, or an earlier stage, for one of its composites
(`Number.needs`), and a number its final methods leave composites in goes
through the steps again. Both modes run their numbers as concurrent jobs in a
`CpuPool` (`jobs.py`) of `max_threads` CPUs. `standard` is pipelined: each step
is a job, which queues the number's next step once it ends, and the earliest
step queued starts first, then the largest number. A step's first job logs its
start with how many numbers are left. Each job holds one CPU, and a final method
or `yafu` mode's job shares any spare ones with the numbers yet to reach theirs
(ECM is always single-threaded). A level of ECM the model divides into chunks
(`FactoringModel.ecm_chunks`: only where an estimate says it takes over
`ECM_CHUNK_SECONDS`, in whole batches of `ecm_at_once` of about that each) is
returned by `Number.factor_stage` as a `ChunkedLevel`, and its step's job
returns a `PendingStep` for each chunk (the pool's `work` may return `Several`
items), one-CPU jobs. The first chunk keeps its step's priority, and its job
then claims and runs the chunks still to start in turn
(`Number.claim_ecm_chunk`, checking `_skip` before each), so the level goes on
at least as on one CPU; the others are the pool's fillers (`filler`): their
priority puts them after every other step, final included (`_priority`), and
they don't count in R, queued or running, so they only take CPUs nothing else
wants. The job that ends the level's last chunk (`Number.end_ecm_chunk` returns
True) queues the number's step again, so a number has one level in flight. A
chunk not started that the pool skips, or leaves queued when the run ends (in a
`finally`, so even if a rule raises), is passed to the pool's `dropped`, which
counts it as ended unless claimed (`Number.drop_ecm_chunk`), so a level never
waits for it. A final method or `yafu` mode's job also holds at least the CPUs
the model says it needs (`Number.final_cpus`, the pool's `needs`), sized for the
method each composite is to run, one explored included: an item needing more
than are free waits for them, starting ahead of all else once they are, and
meanwhile only items the pool's `duration` (`_pending_duration`, or in `yafu`
mode `Number.final_duration`) estimates to end before it could start may start
past it (backfill, `_RunState._backfill`), holding just what they need. The
rule gives a `Duration`: `likely` (a run interval's low end where `_run_spread`
trusts it, else the estimate) sets when a running job is due to end, asked as
it starts, and `longest` (the high end, else `ESTIMATE_SAFETY` times the
estimate) whether a candidate ends by the waiting item's start, from the clock
when it would start (`FactoringModel.stage_duration`, `ecm_chunks_duration`,
`job_duration` on the CPUs a final job needs; a level's first chunk counts the
chunks still to start). The waiting item's start (`_waiting_start`, absolute)
is when the running jobs due to end soonest free what it lacks, and never if it
lacks one with no estimate or past its likely end. Backfill is by estimate:
what a job runs beyond it (a split cofactor's stages in the same job, a
fallback) isn't predicted, so the waiting item is delayed by however far a
backfilled job overruns its longest estimate. Candidates are the queue sorted
once per round, each considered once. A job's tools
read their thread count from `job_cpus()`, which `limit_threads` caps for a
method the job wasn't sized for (a fallback, or the method chosen where the
exploration it was sized for could no longer be made, `Number._sized`), and
`logged_run` records each run's layout through `watch_run`. Interrupts, time
limits and assignment expiry are checked before each job starts, and a number
whose final method is sure to outlast its assignment (`Number.cannot_finish`) is
skipped as expired and its assignment dropped (`ResultSink.drop`), so no later
run resumes it.

**Number** (`number.py`): holds `prime_factors` and `composite_factors` for one
input and runs each method over its remaining composites. It reports progress
through the `ResultSink` protocol (`checkpoint` for partial progress, `submit`
when complete), which backends implement; this keeps `number` from importing the
backends. Each composite's next step is `FactoringModel.decide`'s; a level of
ECM explored runs in its stage step (asked with `only="stage"`, claimed as it
runs), a final method explored in the final step in place of the one chosen
(`only="final"`, claimed with the job's `time_left`), and a failed final method
falls back to those `FactoringModel.fallbacks` allows. A composite found with
the cofactor by a run of ECM inherits only the work from before it
(`cofactor_only`): the factors YAFU reports the curves found
(`parse_yafu_ecm_found`), or failing that, all but the largest, and every
composite but the number itself is noted as inherited, which `RunLog` records as
not fresh. A level of ECM runs the curves of it left
(`progress.level_curves_left`), so one interrupted, or a cofactor's inherited,
isn't run again in full, and the model costs and values such a level for those
curves (`FactoringModel._partial_stage`). A level's chunks run at once
(`run_ecm_chunk`), so the factors, the progress, the `ChunkedLevel` and the
checkpoints they make are guarded by the number's `_lock`, and the factor lists
are replaced whole. Each chunk is its own run and checkpoint; one that finds
nothing adds its curves to every composite of the level's `lineage` still left,
and one that finds a factor drops the chunks not started and splits each it
divides (`refine_by_found`) as a single run would, the found parts keeping the
work from before it. A chunk already running goes on, and its misses count on
the cofactor. A factor is logged once, as it splits a composite, rather than by
`factor_ecm` for each chunk. The failures of a level's chunks count once toward
the tool's streak (`ToolFailures.counted_once`), and only the first sets the
number aside. The level ends, telling the explorer once, with the last chunk to
end or be dropped.

**Analyzer** (`analyzer/main.py`): reports `FactoringModel.report` for a size:
the decisions for a fresh composite whose steps all find nothing (after a
reported pretest, with `--pretest-ratio`), with each step's cost, its source and
chance, each final method's status, and what production explores at the size
and why (`Explorer.explain`), or why nothing. It
opens the state database read-only (`StateDatabase(read_only=True)`, which
requires the current schema), taking the YAFU version from the latest session on
the CPU (`costs.latest_versions`).

**Benchmark** (`benchmark/`): `benchmark-threads` (`threads.py`) times ECM,
SIQS, YAFU NFS and CADO-NFS through `run_yafu` and `run_cado_nfs` directly, so
no runs are recorded, on seeded balanced semiprimes from `composites.py`.
ECM runs a fixed number of curves at a level's B1, and its `check_output`
rejects a run whose curves differ (AVX-ECM rounds them up to 8 a thread). YAFU
NFS uses `run_yafu`'s `check_tool` with `number.check_yafu_nfs_output`, as
`factor_yafu` does, so YAFU not running its own NFS counts as a failure of YAFU.
Each round is one set of composites that every layout (threads × jobs using
exactly `--cpus`) factors, so layouts are compared round by round on the same
work. It keeps its measurements apart from real work
(`Config.thread_benchmark_path`), and works in and locks only
`Config.benchmark_work_path`, so it can run alongside factortool.

**Tuning** (`tune/`, `costs.py`): `tune` (`tune/main.py`) runs the steps on
generated balanced semiprimes through the `run_*` functions of `number.py`,
which record a run, as jobs of a `CpuPool`, recording them in the database as
tuning runs (`RunLog(tuning=True)`). A level of ECM runs in batches of up to
`ECM_BATCH_CURVES` curves (`ecm_batch`), and YAFU's start-up is its own step
(`ECM_STARTUP`, runs at `ECM_STARTUP_B1`); each level's estimate comes from the
one ECM model (`EcmLevelFit`, below), and a level whose start-up error would
narrow more from a start-up run than a batch's (`EcmEstimate.startup_dominates`)
is a term of the start-up's runs, so runs of the start-up are made for it. Runs
of rho, P-1 and ECM that found a factor stopped early, so they count as made but
aren't fitted; a run of such a step is valued, and counted while being made, as
the share of a run it is usable (`FactoringModel.usable`: the tuning runs near
the size that went in full, `_NEIGHBOURS`, beside theory's chance for a balanced
semiprime as `USABLE_PRIOR_RUNS`, scaling `_Moments`' sums and a term's chance
of an estimate, `PlanState.found`). After runs end, a refit in a process of its
own (`refit_pickled`; holding the GIL here would delay the threads timing the
runs) builds production's `FactoringModel` from every run (the production
configuration's `max_threads` and job limit, not `--max-threads`) and assesses
it (`tune/planner.py`, `assess`). The target is each size's expected cost:
`FactoringModel.fresh_plan` gives the stages a fresh composite runs, and each
stage, the next ECM level and every final method that may be the cheapest is a
`Term` weighted by its share of the plan's own cost (the cofactors left out run
the same steps a little smaller; a contender weighs no more than the method
chosen), its half-width that of its estimate, or `MAX_HALF_WIDTH` with none near
the size. A term with no estimate keeps its size unsettled only if it matters
(`Term.matters`: its step has no runs at all, its weight times `MAX_HALF_WIDTH`
is over `NEGLIGIBLE_SHARE` of the precision, or it is `needed`), and otherwise
counts at `MAX_HALF_WIDTH`. A step whose lack of a cost has the model defer to
the built-in policy anywhere in the fresh plan (`FreshPlan.lacking`,
`FactoringModel.lacking`) is a `needed` term (`_needed`), which counts at least
the precision until it has an estimate, so a size settles only once the model
decides every step itself; one tuning has an estimate for but the model lacks
(as ECM planned with other engines) is `unmeasurable` instead, and a policy
decision for cofactors with no final cost (`FreshPlan.cofactors`,
`FactoringModel.cofactor_gap`) is reason `cofactors`, with no term. Final
methods are costed on the threads tuning can run them on (production's capped at
tuning's CPUs), so no term rests on a serial share no run can measure; the
report and `--plan` say where production would use more. A size is settled once
no term that matters lacks an estimate and their root sum of squares is within
`--precision`; `SizeSummary.reasons` says why not (`Unsettled`, a kind, its
numbers and its effect on production's plan; `unsettled_reasons` adds the terms
given up on, only where they keep a size unsettled, and the time limit). The
planner gives reasons and notes (`PlanNote`) as data; `tune/report.py` words
them: the report's table gives a size one short status (`status`), shortened,
never cut, to fit a terminal's width, and below it each reason is explained once
for its sizes (`group_reasons`, `explain`: what keeps them, what it means, what
to do, `Tuner.failure` replacing the time limit where a tool failed). A step
that mostly finds the factor at a size isn't a term there or below
(`FactoringModel.reach`, one rule for tune and production, from tuning runs
only, `CostSource.made`/`split`, which leave tune's checks of ECM out:
`REACH_RUNS` runs near, a run more likely
than not to find it; a level of ECM wherever a lower one is), and the model
costs it there as at the smallest size its runs went in full, if within
`FOUND_CLAMP_DIGITS` of the reach (`FactoringModel._found`); nor is one
`--methods` leaves out, which, if the model needs it, leaves its size unsettled
as `excluded` (`Assessment.unrun` names final methods left out).
`Planner.next_run` takes a probe first (a step with no runs, where it is
cheapest; a final method with no runs at the smallest eligible size where its
first run is short, and one with runs at one size once more `NEAR_DIGITS` above,
`_Assessor.plan_final_probes`: `PROBE_SAFETY` times its time, from `ROUGH_COSTS`
or its projection, within the job limit, or its cost within `SAMPLE_COST_LIMIT`
times another's estimate there, so `ROUGH_COSTS` only bounds a first run's time;
`Assessment.notes` says what isn't probed and how long it would take), then a
pair due (a final method on both thread counts where its count changes between
sizes, on one composite), then the run that most reduces the sizes' excess per
CPU-second predicted (at least `RUN_OVERHEAD`), estimating its effect on each
term by a local intercept-and-slopes fit of the term's window (`_Moments`,
sandwich variance as in `costs.py`, with a final method's serial share, so a run
on the term's threads pins down what the share leaves unknown there), the runs
being made counted as made. A final method is run only where it may be the
cheapest (`_Assessor.final_contenders`: within `SAMPLE_COST_LIMIT` of the
cheapest, and the interval of the ratio of its cost to the cheapest's, their
half-widths combined in quadrature, reaching one, `_may_be_cheaper`), waiting
for its CPUs as production's jobs do; no run starts whose predicted longest time
passes `--time-limit`. Once no such run is worth making, nor any by the
assessment itself with none in flight (`Planner._runs_left`, but in a forecast),
it takes a check of ECM (`_checks`, kind `"check"`): a run of a level as
production makes it (`check_curves`: the whole level or its first chunk,
`Sample.check_curves`), where that is more curves than a batch as YAFU rounds
them and no more likely than not to find the factor
(`FactoringModel.ecm_found_chance`, which is also its chance of being usable),
once the level has an estimate at the largest size whose fresh plan runs it, one
a window of `ECM_B1_WINDOW` from the highest planned down, a check made in full
holding its window (`CostRun.ecm_check`, from the runs' `ecm_check` column,
which `run_ecm(check=True)` sets). Production's assessments (`Setup.only`) have
none. A check is pooled like any run, but no term needs it or counts on it
(`_stuck`, `StallGuard.observe`), and tune logs it
beside its estimate (`log_check`); `refit` adds `check_results` to the
assessment, each check beside the estimate of an `EcmFit` of every run but the
checks, which the report tabulates (`fit_check_columns` leaving out columns to
fit a terminal) and explains (`explain_checks`, a miss as possibly chance, one
in 20 being, several on one side as likely meaning the estimates are off). A
term with an estimate but no runs in its window combines a run with its
estimate's own variance, so a run never widens it. A
term no run may make informs (`Assessment.stuck`) counts for nothing in choosing
(`PlanState`), as one given up on does, so its size's other terms are narrowed
only to the precision, and no sample is chosen more often since the refit than
its own terms need (`Planner.need`, up to `MAX_REPEATS`). `StallGuard` gives up
on a term that `STALL_REFITS` refits in a row after runs aimed at it haven't
narrowed. The runs are chosen in another process (`PlanSession`, which holds the
planner and the stall guard, called through `plan_adopt`, `plan_next_run` and
`plan_outcome`; the assessment passes through the tuner pickled), so the tuner
does next to nothing but wait. Tune's own work never shares a CPU with a run it
times: a refit holds a CPU like a run (`Tuner._held`), taking the next to come
free before any run unless a run chosen waits for CPUs, and the chooser is asked
only when a CPU is free for the run. A refit is due (`_refit_due`) once nothing
runs or no run is chosen, or once the runs ended since the last began have held
`REFIT_SPACING` times its CPU time or number `REFIT_RUNS_PER_CPU` a CPU (at
least `REFIT_MIN_RUNS`), which bounds the runs chosen from a stale assessment;
the debug log says why each refit starts and why free CPUs wait. Both processes
also take the lowest priority (`start_worker`: SCHED_IDLE on Linux, niceness 19,
or Windows's idle class), ignore SIGINT, SIGTERM and SIGHUP, and end with tuning
(`PR_SET_PDEATHSIG` on Linux, and a thread waiting on the parent); a call to the
chooser gives up after `PLAN_TIMEOUT`. The refit runs while runs go on, the runs
ended since it began counting as being made, and tuning ends only once a refit
after every run needs none. `simulate` runs the planner in simulated time:
`--plan`'s forecast (no refits), and the tests' simulations against a synthetic
cost law (refits as runs end, or every few runs to save time).

**Costs** (`costs.py`, `scaling.py`): `load_cost_runs` reads tuning and
production runs alike on the same CPU model and tool versions, each costing wall
time × threads, leaving out contended runs (`contended`: CPU time under
`CONTENDED_SHARE` of wall time × t / (1 + `CONTENDED_SERIAL_SHARE` (t − 1)),
allowing for Amdahl serial phases, for runs of at least `CONTENDED_MIN_TIME`, a
second, as a shorter run's time off the CPU is its start-up and the tuner's own
work rather than contention; tune warns of each) and, as `usable_runs`, those
that stopped early. `CostFit` estimates a step at a size only from its runs
within `NEAR_DIGITS` (tricube weights): weighted least squares of log cost on
digits, an intercept per parameter set drawn toward a common one
(`SET_OFFSET_SD`), the slope's Gaussian prior (`slope_prior`) centred on the
same fit over `SLOPE_WINDOW` × `NEAR_DIGITS` (`slope_centre`, itself drawn
toward `law_slope` of `COST_FEATURES`, NFS's scaled by `_NFS_EFFECTIVE_SHARE` to
its recorded slope, and that law with fewer than two sizes), its deviation
`slope_sd` (the method's share of the larger of the centre and the law, combined
with the centre's own deviation), and a prior on the noise worth
`NOISE_PRIOR_RUNS` runs. So a run changes estimates only within `SLOPE_WINDOW` ×
`NEAR_DIGITS` of it, beyond `NEAR_DIGITS` only through the slope prior (a tested
property), and one size's runs give estimates within reach. The final methods'
fits add ln(1 + s (t − 1)) for a run on t threads, the serial share s
(`ThreadScaling`) fitted only where the window's runs had different threads,
with a fixed prior N(`DEFAULT_SERIAL_FRACTION`, `SERIAL_PRIOR_SD`²); `estimate`
takes the threads (one by default). The mean is the log-median plus half the
variance, with 95% intervals of the mean and of one run, and a size with no runs
within reach has no estimate. Estimates are cached on the fit.

ECM's curves are one model (`EcmFit`), not a fit per B1: a run costs S + curves
× exp(a + α ln(B1/B1₀) + β (d − d₀)), every run of ECM of any curve count
(tuning's batches and checks, an older schedule's, production's whole levels)
pooled, but
each pair of engines (`CostRun.engines`) fitted apart. At (B1₀, d₀) it fits the
pair's runs within `NEAR_DIGITS` and `ECM_B1_WINDOW` in ln B1, the product of
the two tricube weights, by Gauss-Newton on the log cost (`_EcmWindowFit`): S
has a prior from the `ECM_STARTUP` `CostFit` at d₀ (or `ECM_DEFAULT_STARTUP`,
weak, without one, as production makes no start-up runs), α one of
N(`ECM_B1_EXPONENT`, `ECM_B1_EXPONENT_SD`²), β one centred like `CostFit`'s
slope (`EcmFit._slope`: one solve of the same fit over `SLOPE_WINDOW` ×
`NEAR_DIGITS` at scale one, `_EcmWindowFit.quick`, whose parameters also start
the fit at the size), and a only a weak one. A run's variance in the log is
`ECM_NOISE_SHARE`² + (`ECM_NOISE_SECONDS` / cost)², times a scale fitted with a
`NOISE_PRIOR_RUNS` prior, so runs that are nearly all start-up count by what
they tell (their derivative in a is small) rather than being dropped. The same
locality property holds and is tested. The engine pair is the one asked for (the
model passes `planned_work`'s) or of the nearest runs (`engines_near`); curves
are rounded to what the pair's stage-1 engine runs at once (`ecm_at_once`, a
per-engine constant). `fit_costs` exposes each schedule level with runs within
reach in ln B1 as a step (`EcmLevelFit`, a run of the level's curves), so
`Mapping[Step, StepFit]` serves the planner and model as before; `ecm_estimate`
gives an `EcmEstimate` (total, S, `startup_dominates`, engines).

**Model** (`model.py`): `FactoringModel` decides each composite's next stage
(`STAGES`: TF, rho, P-1, each ECM level) or final method from its state, its
size and its `CompositeProgress`. Its position is the stage after the last it
ran (`stage_position`), so a skipped stage stays skipped. A t-level of ECM the
backend reported (`reported_t_level`) counts as the levels whose B1 is no higher
than its (`reported_ecm_level`), so the pretests are skipped too, and as work
that missed in the posterior. The fit of the depth weights reads the t-levels
each backend first reported (`reported_pretests`). The plans from there are each
subset of the remaining pretests, then ECM level by level, and each is valued by
backward induction along the path where no step finds a factor
(`_chain_values`): a stage costs its fitted cost, plus, when it finds a factor,
the cost of completing the cofactor (`children_values`, a table by size and
stage for untouched composites, which may skip stages), and otherwise the cost
from the next point, stopping where the final method is cheaper. A stage with no
cost is never valued as free: plans stop at the first without a cost near the
size, a cofactor's chain doesn't run one without a fit (`_stage_cost` is
infinite), and where the built-in policy runs the next stage and it has no cost,
the policy decides. Planned ECM takes the B2 and engines of its B1's runs
(`load_ecm_bounds`, `planned_work`), or failing those the engines of the nearest
runs of ECM, and its curves as that engine rounds them; a level is costed for
those curves and that pair. A fit isn't extrapolated below its runs (`_clamp`),
but a stage out of reach at the size (`reach`, `_found`) is costed there as a
cofactor's, at the smallest size its runs went in full.
`fresh_plan` takes a plan's stages together but decides again at a point where
the built-in policy would (`defers`), recording why (`FreshPlan.lacking`), so
that it matches `report` and production.
Decisions are cached by state, depth weights included. A step's chance comes
from `pretesting.FactorPosterior`: prime factors as a Poisson process over digit
bins (Mertens), up to half the composite's size, conditioned on its being
composite, thinned by the miss chances of `chances.py` (Dickman's rho, as
GMP-ECM's model, for P-1 and ECM) for the work run on it and for each `DEPTHS`
of pretesting elsewhere, whose weights `fit_depth_weights` fits per backend by
EM to the outcomes of fresh composites (`load_outcomes`). A composite that
inherited its work takes the depth weights kept with its progress, which
`split_weights` reweights at each split by the factor found. `efficiency.py`
fits each ECM engine pair's curves against theory from tuning's runs. Costs come
from one fit per step over tuning and production runs (`CostSource`), a level of
ECM from the one ECM model; a composite's own size needs runs within reach
(`strict`), while a cofactor's below every run is clamped up. Without a final
cost, `_default_decision` is the built-in policy. A cofactor with no final cost
near its size is bounded by the cheapest at the nearest larger size with one
(`_cofactor_final_cost`), and with none, `children_values` is NaN there and the
policy decides, rather than valuing finding a factor as free. Where `decide`
finishes a composite, an attached `model.Explorer` may replace that decision
(`Decision.explore`); with none, or with `explore_share` 0, decisions are the
model's alone. `may_outlast` is the cautious deadline check of an exploration
(the longest likely run on the CPUs `job_threads` gives), beside the optimistic
`cannot_finish`. A final
method is costed on the threads the job limit (`Config.job_limit`:
`max_job_duration`, or ten minutes) has it need (`final_estimate`,
`scaling.JobSizing`: the fewest on which the local fit's single-threaded cost
times `ThreadScaling.wall_factor` at the size is within the limit), from the fit
at those threads, wherever final costs are compared (final order, fallbacks,
`_decide`, `children_values`, the analyzer); so a job limit
above every cost decides exactly as none. `job_threads` adds the CPUs on which a
job's long runs, one after another, end before a deadline (a run with no fit at
all takes every CPU above `DEFAULT_NFS_DIGITS`; one with no runs near its size
is projected, `CostFit.project`), and `cannot_finish` judges a run sure to
outlast one only from at least `MIN_SKIP_RUNS` runs near the size, within the
sizes they cover, by a provable lower bound: perfect scaling over every CPU of
the largest of the low ends on the runs' thread counts divided by them, whatever
share is fitted. Deadline sizing (`_longest`) trusts an interval's ends only
from runs near the size within the sizes they cover (`_run_spread`, not
`extrapolated`), the narrowest of its intervals on one thread and on the threads
those runs had, so neither an interval at the edge of reach nor an unmeasured
serial share's prior makes a job take every CPU; where the share is measured,
the fit's own interval at the threads tested counts too, as it holds the share's
uncertainty; otherwise sizing uses the estimate itself. In `yafu` mode the model
sizes jobs from the fit of `yafu`, and chooses nothing (`load(chances=False)`).

**Exploration** (`explore.py`): `explorer_for` assesses the batch's sizes with
the planner (`assess`, `Setup.only` limiting it to the sizes fetched, at
`DEFAULT_PRECISION`, with `load_tuning`'s reach), and budgets `explore_share` of
each composite's `SizeSummary.unsplit` (its size's planned stages and final
method on the job-limit threads, all assumed to find nothing). `Explorer.options`
ranks, per size, chosen method and ECM level, what real work can measure: a
final method's probe (`Candidate` kind `"probe"`, sized by its rough cost on the
CPUs `job_threads` gives it through `Explorer.rough_cost`, value infinite, once),
a contender's `Term` (`role="final"`, within `SAMPLE_COST_LIMIT` of the chosen
one's `Term.cost`), and the next level beyond the fresh plan's (`next_level`,
only on a composite whose `stage_position` is that level), each valued as
`Planner.next_run` values a run (`PlanState.gain` of `Planner.informs` over its
surplus, at least `RUN_OVERHEAD`). A method with no estimate near the size (or a
probe) is charged its cost times e to its half-width, and explored once a size.
`explore` takes the first option in time (`cannot_finish`, `may_outlast`) that
fits the job (`job`: the method it was sized for, or `job_threads` within its
CPUs) and is affordable: within the budget left, a cold start (a final method's
first exploration in the batch, no estimate near, no troubled runs near:
`load_troubled`), or for the first over-budget option only, the session-seeded
`draw` below budget left over surplus. A claim spends the surplus and counts the
run in the `PlanState`; `Number` reports how it ended (`FactoringModel.explored`
→ `Explorer.finished`), and a failure uncounts it and blocks the method for the
batch. Ranks are cached until a claim or failure, all under a lock. `notice` is
the thin-data line; the tune forecast's time is left out, as `simulate` takes
seconds where much is lacking, which a batch shouldn't wait for.

**External tools** (`tools.py`): `run_tool` runs YAFU and CADO-NFS in a
temporary directory under `work_path` (`util.get_work_dir`, which copies and
rewrites `yafu.ini`). It tracks running processes so `abandon_tools` can kill
their whole trees (a Windows job object, or a POSIX process group), enforces
deadlines (`tool_deadline`, with `time_left` for the current one), and warns
about long runs. CADO-NFS's workers daemonize, leaving its tree, so on Linux it
runs under `reaper.py` (`detached_helpers`), a child subreaper that kills and
reaps them, counting their CPU time; elsewhere on POSIX, that run's CPU time is
unknown. `tool_failures` is a module-level singleton counting consecutive
failures per method across runs; three in a row raise `ToolError` (exit 4).
`tests/conftest.py` resets it for every test.

**Backends** (`backends/`): the `Backend` protocol plus `BaseBackend`, which
implements fetching, resuming retained work, and a background submission worker
thread. Concrete backends (`factordb.py` via JSON-RPC, `mersenne_ca.py` via the
assignment service) only describe their service, largely through class
attributes such as `assigns_work`, `accepts_partial_results`,
`submit_batch_size` and `transient_status_codes`. A service may report the
t-level of ECM a composite has had (`FetchedComposite`), which is kept as its
progress and passed to YAFU as `-work` in `yafu` mode. `factory.create_backend`
picks one. All HTTP goes through `http.HttpClient` (rate limits persisted across
runs, retry with backoff, `PermanentHttpError` for refusals → exit 5).

**Persistent state** (under `state_path`): everything is in the SQLite database
`factortool.db` (`database.py`); the `stats.json` of earlier versions is left
unread. `StateDatabase` shares one connection between threads and runs
`transaction()`s one at a time, and the schema is a list of versions applied in
turn (`SCHEMA`, `PRAGMA user_version`), so a change to it is a new version. It
uses WAL with `synchronous = NORMAL`, so a commit waits for the disk only at
checkpoints: a killed run loses nothing, but a power loss or OS crash can lose
the last few commits. Numbers and factors are stored as decimal text, and
factors once each with their multiplicity, in a table for the record they belong
to. The database holds pending submissions (`submissions.py`), assignments with
the work done on each composite, ECM as the list of work run (`assignments.py`,
`progress.py`), the pretesting backends reported, rate limits, batch
measurements, tool failure streaks, and every run with its factors, grouped by
session (`runs.py`: `logged_run` records a run however it ends). A result is
recorded as soon as it's ready and removed only once the backend accepts or
rejects it, so nothing is lost if a run dies. The stores keep what they hold in
memory too, so that after a failed write the next write, or closing the store,
writes it all. `legacy.py` imports and then deletes
the state files of earlier versions; their paths are the remaining `Config`
properties.

**Interrupts** (`interrupt.py`): `InterruptState` escalates with each signal.
Level 1 stops fetching, level 2 stops starting factorizations, level 3 abandons
the running tool (raising `Interrupted` inside `abortable`), and one more exits
at once. SIGTERM and SIGHUP act as level 3. Code checks `stop_fetching` and
`stop_factoring`, and waits with `interrupts.wait` rather than sleeping.

## Testing Notes

- `tests/helpers.py` provides `make_config` (a real validated `Config`),
  `make_number`, `ecm_run` (what a stand-in for `factor_ecm` returns),
  `state_database` (a configuration's database, closed after the test) and
  `fake_time`. `tests/conftest.py` provides a `database` fixture. Tests replace
  a module's `time` binding with `fake_time(...)` instead of patching the `time`
  module, which would affect every thread, pytest's included.
- Tests may access private members (allowed by the Ruff and basedpyright
  settings for `tests/`).
- `tests/simulation.py` runs batches of standard mode's jobs through the pool's
  own scheduling (`jobs._RunState`) on a simulated clock, with stand-ins for
  the engine's numbers, steps and chunks, to compare job orders on scenarios of
  batch sizes and estimates (`tests/test_job_order.py`). Ordering by each
  number's size before its step cut idle CPUs and completion times in batches
  of mid-size numbers (more so on 8 CPUs than 16), but was rejected for delaying
  the smaller numbers of mixed batches (mean completion 6-24% later on 16 CPUs,
  far later on 8).
