# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""The SQLite database holding the state kept between runs."""

from __future__ import annotations

import contextlib
import sqlite3
import threading

from abc import ABC, abstractmethod
from collections import Counter
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

from loguru import logger

# How long a statement waits for another connection's lock before failing, in seconds. WAL mode keeps readers such as
# the dashboard from blocking a writer, so this covers checkpoints and the other writers sharing the database: tune, and
# a continuous run's helper process, which deletes old runs at each refit (retention.prune_runs) while the run holds a
# CPU free for it.
BUSY_TIMEOUT = 30.0

# The bytes the WAL is cut down to once checkpointed, if it grew past them.
WAL_SIZE_LIMIT = 4 * 1024 * 1024

# The tables of each version of the schema, applied in turn to bring an older database up to date. Numbers and
# factors, which may exceed SQLite's 64-bit integers, are stored as decimal text. Times are Unix timestamps.
SCHEMA: tuple[str, ...] = (
    """
    -- One invocation of factortool, which its runs belong to. It records what was fetched and on what machine.
    CREATE TABLE sessions (
        id INTEGER PRIMARY KEY,
        started_at REAL NOT NULL,
        backend TEXT NOT NULL,
        factoring_mode TEXT NOT NULL,
        min_digits INTEGER,
        max_digits INTEGER,
        skip_count INTEGER,
        sequential INTEGER,
        cpu_model TEXT,
        cpu_set TEXT,
        yafu_version TEXT,
        cado_nfs_version TEXT
    ) STRICT;

    -- One run of a factoring method on one composite. Columns that are NULL were not measured.
    CREATE TABLE runs (
        id INTEGER PRIMARY KEY,
        session_id INTEGER REFERENCES sessions (id) ON DELETE SET NULL,
        method TEXT NOT NULL,
        n TEXT NOT NULL,
        digits INTEGER NOT NULL,
        started_at REAL NOT NULL,
        wall_time REAL,
        cpu_time REAL,
        threads INTEGER NOT NULL,
        cpus INTEGER,
        concurrent_jobs INTEGER,
        tuning INTEGER NOT NULL DEFAULT 0 CHECK (tuning IN (0, 1)),
        outcome TEXT NOT NULL CHECK (outcome IN ('split', 'no_factor', 'tool_failure', 'abandoned')),
        ecm_b1 INTEGER,
        ecm_b2 INTEGER,
        ecm_curves INTEGER,
        ecm_stage1_engine TEXT,
        ecm_stage2_engine TEXT,
        parameters TEXT,
        parameter_set TEXT
    ) STRICT;

    CREATE INDEX runs_method_digits ON runs (method, digits);

    -- The factors a run found, which multiply back to its composite if it split it.
    CREATE TABLE run_factors (
        run_id INTEGER NOT NULL REFERENCES runs (id) ON DELETE CASCADE,
        factor TEXT NOT NULL,
        multiplicity INTEGER NOT NULL CHECK (multiplicity > 0),
        PRIMARY KEY (run_id, factor)
    ) STRICT;

    -- Factorizations, complete or partial, waiting to be accepted or rejected by a backend, in the order they were
    -- queued.
    CREATE TABLE submissions (
        id INTEGER PRIMARY KEY,
        backend TEXT NOT NULL,
        n TEXT NOT NULL,
        expires_at REAL NOT NULL,
        UNIQUE (backend, n)
    ) STRICT;

    CREATE TABLE submission_factors (
        submission_id INTEGER NOT NULL REFERENCES submissions (id) ON DELETE CASCADE,
        factor TEXT NOT NULL,
        multiplicity INTEGER NOT NULL CHECK (multiplicity > 0),
        PRIMARY KEY (submission_id, factor)
    ) STRICT;

    -- Composites a backend assigned to this client that are not yet finished.
    CREATE TABLE assignments (
        id INTEGER PRIMARY KEY,
        backend TEXT NOT NULL,
        n TEXT NOT NULL,
        expires_at REAL NOT NULL,
        UNIQUE (backend, n)
    ) STRICT;

    -- The factors found so far for an assignment, which multiply back to its number.
    CREATE TABLE assignment_factors (
        assignment_id INTEGER NOT NULL REFERENCES assignments (id) ON DELETE CASCADE,
        factor TEXT NOT NULL,
        multiplicity INTEGER NOT NULL CHECK (multiplicity > 0),
        PRIMARY KEY (assignment_id, factor)
    ) STRICT;

    -- The work done on each remaining composite of an assignment.
    CREATE TABLE composite_progress (
        id INTEGER PRIMARY KEY,
        assignment_id INTEGER NOT NULL REFERENCES assignments (id) ON DELETE CASCADE,
        n TEXT NOT NULL,
        UNIQUE (assignment_id, n)
    ) STRICT;

    CREATE TABLE completed_pretests (
        progress_id INTEGER NOT NULL REFERENCES composite_progress (id) ON DELETE CASCADE,
        method TEXT NOT NULL CHECK (method IN ('tf', 'rho', 'pm1')),
        PRIMARY KEY (progress_id, method)
    ) STRICT;

    -- The ECM work run on a composite, as it ran, in order. B2 and the engines are NULL where they aren't known.
    CREATE TABLE ecm_work (
        progress_id INTEGER NOT NULL REFERENCES composite_progress (id) ON DELETE CASCADE,
        position INTEGER NOT NULL,
        b1 INTEGER NOT NULL,
        b2 INTEGER,
        curves INTEGER NOT NULL CHECK (curves > 0),
        stage1_engine TEXT,
        stage2_engine TEXT,
        PRIMARY KEY (progress_id, position)
    ) STRICT;

    -- When the latest rate limit a backend imposed ends.
    CREATE TABLE rate_limits (
        backend TEXT PRIMARY KEY,
        until REAL NOT NULL
    ) STRICT;

    -- The throughput measured for each recently used work selection, which sizes batches. A max_digits of 0 means no
    -- limit, so that the selection can be a primary key.
    CREATE TABLE batch_measurements (
        backend TEXT NOT NULL,
        factoring_mode TEXT NOT NULL,
        max_threads INTEGER NOT NULL,
        min_digits INTEGER NOT NULL,
        max_digits INTEGER NOT NULL,
        skip_count INTEGER NOT NULL,
        sequential INTEGER NOT NULL,
        last_update REAL NOT NULL,
        numbers REAL NOT NULL,
        seconds REAL NOT NULL,
        largest_batch INTEGER NOT NULL,
        PRIMARY KEY (backend, factoring_mode, max_threads, min_digits, max_digits, skip_count, sequential)
    ) STRICT;

    -- How many times in a row each factoring method's tool has failed, for methods that have.
    CREATE TABLE tool_failure_streaks (
        method TEXT PRIMARY KEY,
        streak INTEGER NOT NULL CHECK (streak > 0)
    ) STRICT;
    """,
    """
    -- Whether a run's composite came to factortool as it is, rather than as a factor of a composite that factortool's
    -- own work split, which leaves what was done on it elsewhere unknown. NULL for tuning runs and earlier runs.
    ALTER TABLE runs ADD COLUMN fresh INTEGER CHECK (fresh IN (0, 1));

    -- For a composite that inherited its work, the weights of the depths of pretesting its factors may have had, as a
    -- JSON list, or NULL for the backend's.
    ALTER TABLE composite_progress ADD COLUMN depth_weights TEXT;

    -- The runs of a composite, as the fit of a backend's pretesting reads them.
    CREATE INDEX runs_n ON runs (n);
    """,
    """
    -- The t-level of ECM a backend reported had been run on a composite, or the composite it is a factor of, before it
    -- was fetched, or NULL if none was reported.
    ALTER TABLE composite_progress ADD COLUMN reported_t_level REAL CHECK (reported_t_level > 0);

    -- The t-level of ECM a backend first reported had been run on each composite it handed out, as the fit of the
    -- backend's pretesting reads it. It is kept apart for each backend, as another backend handing out the same
    -- composite doesn't report it, so the fit of its pretesting elsewhere learns it as such.
    CREATE TABLE reported_pretests (
        backend TEXT NOT NULL,
        n TEXT NOT NULL,
        t_level REAL NOT NULL CHECK (t_level > 0),
        PRIMARY KEY (backend, n)
    ) STRICT;
    """,
    """
    -- The CPU time recorded for runs of CADO-NFS before its workers were counted, which on POSIX systems left them
    -- out, and so would make every such run look contended. Runs don't record their platform, so Windows's, which
    -- counted them, are cleared too.
    UPDATE runs SET cpu_time = NULL WHERE method = 'nfs_cado';
    """,
    """
    -- Whether a tuning run of ECM is a check of its estimate, a level run as factortool runs it rather than a batch of
    -- a few of its curves. Earlier runs are none.
    ALTER TABLE runs ADD COLUMN ecm_check INTEGER NOT NULL DEFAULT 0 CHECK (ecm_check IN (0, 1));
    """,
    """
    -- The CPUs a run's job held and the most jobs running at once while it ran, which nothing read.
    ALTER TABLE runs DROP COLUMN cpus;
    ALTER TABLE runs DROP COLUMN concurrent_jobs;
    """,
    """
    -- The polynomials the session's YAFU runs rho with, as it reported them, which builds of one version may differ
    -- in. Earlier sessions didn't ask.
    ALTER TABLE sessions ADD COLUMN rho_polynomials INTEGER CHECK (rho_polynomials > 0);
    """,
    """
    -- How the session's YAFU runs P-1, as it reported it, which builds of one version may differ in: the bases of its
    -- vectorized P±1, or 0 for GMP-ECM's P-1, those continued in stage 2, and the bound stage 2 runs to. Earlier
    -- sessions didn't ask.
    ALTER TABLE sessions ADD COLUMN pm1_vector_bases INTEGER CHECK (pm1_vector_bases >= 0);
    ALTER TABLE sessions ADD COLUMN pm1_stage2_bases INTEGER CHECK (pm1_stage2_bases BETWEEN 0 AND pm1_vector_bases);
    ALTER TABLE sessions ADD COLUMN pm1_b2 INTEGER CHECK (pm1_b2 > 0);
    """,
    """
    -- The numbers a factoring session took on, when, and when and how each ended, both NULL while it is in hand. A
    -- number may be taken on again in a session once its assignment has expired.
    CREATE TABLE session_numbers (
        id INTEGER PRIMARY KEY,
        session_id INTEGER NOT NULL REFERENCES sessions (id) ON DELETE CASCADE,
        n TEXT NOT NULL,
        digits INTEGER NOT NULL,
        taken_at REAL NOT NULL,
        ended_at REAL,
        outcome TEXT CHECK (outcome IN ('factored', 'failed', 'expired', 'unfinished', 'not started'))
    ) STRICT;

    -- Counting a session's numbers by outcome, and those factored lately, reads this index alone.
    CREATE INDEX session_numbers_session ON session_numbers (session_id, outcome, ended_at);

    -- The jobs a factoring session is running, as it last wrote them, each with the CPUs it holds, numbered from zero
    -- among the session's, as ranges such as "0-3,6", the digits of the composite it works on, if any, and the seconds
    -- it was expected to take, if estimated.
    CREATE TABLE active_jobs (
        session_id INTEGER NOT NULL REFERENCES sessions (id) ON DELETE CASCADE,
        id INTEGER NOT NULL,
        cpu_set TEXT NOT NULL,
        label TEXT NOT NULL,
        digits INTEGER,
        started_at REAL NOT NULL,
        expected REAL,
        PRIMARY KEY (session_id, id)
    ) STRICT;

    -- When a factoring session's factoring started, from which its time limits count, once it has.
    ALTER TABLE sessions ADD COLUMN factoring_started_at REAL;
    """,
    """
    -- The jobs a factoring session is running, each with the composite it works on, if any, in place of its digits.
    -- What they were is of no use once their session has ended, and a session clears them as it starts.
    DROP TABLE active_jobs;

    CREATE TABLE active_jobs (
        session_id INTEGER NOT NULL REFERENCES sessions (id) ON DELETE CASCADE,
        id INTEGER NOT NULL,
        cpu_set TEXT NOT NULL,
        label TEXT NOT NULL,
        composite TEXT,
        started_at REAL NOT NULL,
        expected REAL,
        PRIMARY KEY (session_id, id)
    ) STRICT;
    """,
    """
    -- The jobs factoring sessions were running, which are now sent to their dashboards rather than written here.
    DROP TABLE active_jobs;
    """,
    """
    -- A run may also have run away, killed for using more CPU time than its limit, or, as a run of ECM, found its
    -- composite smooth, and a run of YAFU's factor() may be standard mode's rescue of a composite another tool ran away
    -- on or found smooth, which isn't fitted. SQLite can't change a CHECK,
    -- so the runs are copied to a new table, and their factors with them, as dropping the old table would delete them.
    CREATE TABLE runs_new (
        id INTEGER PRIMARY KEY,
        session_id INTEGER REFERENCES sessions (id) ON DELETE SET NULL,
        method TEXT NOT NULL,
        n TEXT NOT NULL,
        digits INTEGER NOT NULL,
        started_at REAL NOT NULL,
        wall_time REAL,
        cpu_time REAL,
        threads INTEGER NOT NULL,
        tuning INTEGER NOT NULL DEFAULT 0 CHECK (tuning IN (0, 1)),
        outcome TEXT NOT NULL
            CHECK (outcome IN ('split', 'no_factor', 'smooth', 'tool_failure', 'runaway', 'abandoned')),
        ecm_b1 INTEGER,
        ecm_b2 INTEGER,
        ecm_curves INTEGER,
        ecm_stage1_engine TEXT,
        ecm_stage2_engine TEXT,
        parameters TEXT,
        parameter_set TEXT,
        fresh INTEGER CHECK (fresh IN (0, 1)),
        ecm_check INTEGER NOT NULL DEFAULT 0 CHECK (ecm_check IN (0, 1)),
        rescue INTEGER NOT NULL DEFAULT 0 CHECK (rescue IN (0, 1))
    ) STRICT;

    INSERT INTO runs_new (
        id, session_id, method, n, digits, started_at, wall_time, cpu_time, threads, tuning, outcome, ecm_b1, ecm_b2,
        ecm_curves, ecm_stage1_engine, ecm_stage2_engine, parameters, parameter_set, fresh, ecm_check
    )
    SELECT
        id, session_id, method, n, digits, started_at, wall_time, cpu_time, threads, tuning, outcome, ecm_b1, ecm_b2,
        ecm_curves, ecm_stage1_engine, ecm_stage2_engine, parameters, parameter_set, fresh, ecm_check
    FROM runs;

    CREATE TABLE run_factors_new (
        run_id INTEGER NOT NULL REFERENCES runs_new (id) ON DELETE CASCADE,
        factor TEXT NOT NULL,
        multiplicity INTEGER NOT NULL CHECK (multiplicity > 0),
        PRIMARY KEY (run_id, factor)
    ) STRICT;

    INSERT INTO run_factors_new (run_id, factor, multiplicity) SELECT run_id, factor, multiplicity FROM run_factors;

    DROP TABLE run_factors;
    DROP TABLE runs;

    -- Renaming the runs renames the reference to them in their factors' table too.
    ALTER TABLE runs_new RENAME TO runs;
    ALTER TABLE run_factors_new RENAME TO run_factors;

    CREATE INDEX runs_method_digits ON runs (method, digits);
    CREATE INDEX runs_n ON runs (n);

    -- A composite a tool ran away on is finished by YAFU's factor(), which a later run resuming it goes straight to.
    ALTER TABLE composite_progress ADD COLUMN rescue INTEGER NOT NULL DEFAULT 0 CHECK (rescue IN (0, 1));
    """,
)

SCHEMA_VERSION = len(SCHEMA)


class DatabaseError(OSError):
    """Raised when the state database cannot be read or written.

    It is an OSError, as a failure to store state is handled like any other failure to write a state file.
    """


class UnusableDatabaseError(Exception):
    """Raised when the state database cannot be used at all, such as one written by a newer version of factortool."""


class StateDatabase:
    """The state database, shared by every thread of a run.

    A single connection is used, guarded by a lock, so that each transaction sees the effects of the ones before it.
    """

    def __init__(self, path: Path, *, read_only: bool = False) -> None:
        """Open the database, creating it or bringing its schema up to date as needed, unless it is opened to read only.

        Opened to read only, as by a utility reporting on it while factortool may be using it, it must exist and have
        the schema this version knows, and nothing is changed.

        Raises:
            UnusableDatabaseError: If the file isn't a usable database, or was written by a newer version, or, opened to
                read only, by an older one.
        """
        self.path: Path = path
        self._lock: threading.RLock = threading.RLock()
        self._read_only: bool = read_only

        # How many transactions the thread holding the lock has open, the outermost one included.
        self._depth: int = 0
        self._writing: bool = False

        try:
            if read_only:
                self._connection: sqlite3.Connection = sqlite3.connect(
                    f"{path.absolute().as_uri()}?mode=ro",
                    timeout=BUSY_TIMEOUT,
                    check_same_thread=False,
                    autocommit=True,
                    uri=True,
                )
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                self._connection = sqlite3.connect(path, timeout=BUSY_TIMEOUT, check_same_thread=False, autocommit=True)
        except (OSError, sqlite3.Error) as e:
            msg = f"Unable to open the state database {path}: {e}"
            raise UnusableDatabaseError(msg) from e

        try:
            if read_only:
                self._check_version()
            else:
                self._configure()
                self._upgrade()
        except sqlite3.Error as e:
            self._connection.close()
            msg = f"Unable to use the state database {path}: {e}. Move it aside to start with fresh state"
            raise UnusableDatabaseError(msg) from e
        except UnusableDatabaseError:
            self._connection.close()
            raise

    def _check_version(self) -> None:
        """Check that a database opened to read only has the schema this version knows.

        Raises:
            UnusableDatabaseError: If it has another schema.
        """
        if (version := self._user_version()) != SCHEMA_VERSION:
            newer = version > SCHEMA_VERSION
            msg = (
                f"The state database {self.path} was written by {'a newer' if newer else 'an older'} version of "
                f"factortool (schema {version}, but this version uses {SCHEMA_VERSION}). "
                + (
                    "Upgrade factortool to use it"
                    if newer
                    else "Run this version of factortool once to bring it up to date"
                )
            )
            raise UnusableDatabaseError(msg)

    def _configure(self) -> None:
        """Set up the connection: foreign keys, the journal mode and how often commits wait for the disk."""
        _ = self._connection.execute("PRAGMA foreign_keys = ON")
        (journal_mode,) = cast("tuple[str]", self._connection.execute("PRAGMA journal_mode = WAL").fetchone())

        # A filesystem that can't share memory between processes, such as a network share, can't use WAL.
        if journal_mode.lower() != "wal":
            logger.warning(
                "The state database {} uses the {} journal mode, as its filesystem doesn't support WAL, so a "
                "reader can hold up factortool",
                self.path,
                journal_mode,
            )
        else:
            # In WAL mode, a commit is synced to disk only at the next checkpoint, so that each one doesn't wait
            # for the disk, which on a batch of small numbers would take longer than factoring them. A killed
            # process still loses nothing, while a power loss or OS crash can lose the last few commits. Other
            # journal modes can be corrupted by a power loss without a sync on every commit.
            _ = self._connection.execute("PRAGMA synchronous = NORMAL")

            # The WAL is reused rather than shrunk once checkpointed, so without a limit it would stay as large as the
            # largest transaction made it, or a compaction, which rewrites the database through it.
            _ = self._connection.execute(f"PRAGMA journal_size_limit = {WAL_SIZE_LIMIT}")

    def _upgrade(self) -> None:
        """Apply the schema versions the database doesn't have yet.

        Raises:
            UnusableDatabaseError: If the database has a newer schema than this version of factortool knows.
        """
        # The version is read within the transaction that applies the schema, so that two processes opening the
        # database at once can't both apply it.
        _ = self._connection.execute("BEGIN IMMEDIATE")

        try:
            if (version := self._user_version()) > SCHEMA_VERSION:
                msg = (
                    f"The state database {self.path} was written by a newer version of factortool (schema "
                    f"{version}, but this version knows up to {SCHEMA_VERSION}). Upgrade factortool to use it"
                )
                raise UnusableDatabaseError(msg)

            # executescript runs within the open transaction, as the connection is in autocommit mode.
            script = "".join(f"{x}\n" for x in SCHEMA[version:])
            _ = self._connection.executescript(f"{script}PRAGMA user_version = {SCHEMA_VERSION};\nCOMMIT;")
        finally:
            self._rollback()

    def _user_version(self) -> int:
        """Read the schema version of the database.

        Returns:
            int: The version.
        """
        (version,) = cast("tuple[int]", self._connection.execute("PRAGMA user_version").fetchone())

        return version

    def close(self) -> None:
        """Close the database."""
        with self._lock:
            self._connection.close()

    def free_share(self) -> float:
        """Give the share of the database's pages that are free, left by what was deleted.

        Returns:
            float: The share.

        Raises:
            DatabaseError: If the database cannot be read.
        """
        with self.transaction(write=False) as db:
            (free,) = cast("tuple[int]", db.execute("PRAGMA freelist_count").fetchone())
            (pages,) = cast("tuple[int]", db.execute("PRAGMA page_count").fetchone())

        return free / pages if pages else 0.0

    def vacuum(self) -> None:
        """Rewrite the database without its free pages, giving their space back (VACUUM).

        It needs as much space again on the disk while it works, and waits for other connections' transactions.

        Raises:
            DatabaseError: If the database cannot be rewritten, or a transaction is open on this connection.
        """
        with self._lock:
            if self._depth > 0:
                msg = "the database can't be compacted within a transaction"
                raise DatabaseError(msg)

            try:
                _ = self._connection.execute("VACUUM")
            except sqlite3.Error as e:
                raise DatabaseError(str(e)) from e

    @contextlib.contextmanager
    def transaction(self, *, write: bool = True) -> Generator[sqlite3.Connection]:
        """Run statements in a transaction, which is committed if the block succeeds and rolled back if not.

        Transactions on different threads run one at a time, and a nested one joins the transaction around it. One that
        doesn't write takes no lock on the database, so that other connections may write while it reads, though it may
        write temporary tables; one that writes takes the lock as it starts, so that it never fails partway for want of
        it.

        Yields:
            sqlite3.Connection: The connection to run the statements on.

        Raises:
            DatabaseError: If the database cannot be read or written.
        """
        with self._lock:
            if self._depth > 0:
                if write and not self._writing and not self._read_only:
                    # Its first write could fail at once, as a read transaction may not take the lock once another
                    # connection has written since it started.
                    msg = "A transaction that writes can't join one that doesn't"
                    raise DatabaseError(msg)

                self._depth += 1

                try:
                    yield self._connection
                finally:
                    self._depth -= 1

                return

            try:
                _ = self._connection.execute("BEGIN" if self._read_only or not write else "BEGIN IMMEDIATE")
            except sqlite3.Error as e:
                raise DatabaseError(str(e)) from e

            self._depth = 1
            self._writing = write

            # Anything but a successful commit, an interrupt during it included, rolls the transaction back.
            try:
                yield self._connection
                _ = self._connection.execute("COMMIT")
            except sqlite3.Error as e:
                raise DatabaseError(str(e)) from e
            finally:
                self._depth = 0
                self._rollback()

    def _rollback(self) -> None:
        """Roll back the current transaction, if one is still open."""
        if self._connection.in_transaction:
            with contextlib.suppress(sqlite3.Error):
                _ = self._connection.execute("ROLLBACK")


class TrackedStore(ABC):
    """A backend's records, tracked in memory and stored as each changes, rewritten whole after a failed write.

    A run whose writes fail carries on, and the next write, or closing the store, stores everything tracked.
    """

    def __init__(self, database: StateDatabase, backend_name: str, records: str) -> None:
        """Initialize the store for a backend, naming its records for the message a failed write logs."""
        self._database: StateDatabase = database
        self._backend_name: str = backend_name
        self._records: str = records
        self._lock: threading.Lock = threading.Lock()
        self._write_failed: bool = False

        # Whether the database may not match the records tracked, after a failed write.
        self._needs_rewrite: bool = False

    def _write(self, write: Callable[[sqlite3.Connection], object]) -> bool:
        """Apply a write, or rewrite every record tracked if an earlier write failed, logging the first failure.

        Requires the lock.

        Returns:
            bool: True if the write succeeded.
        """
        try:
            with self._database.transaction() as db:
                self._write_pending(db, write)
        except OSError as e:
            self._needs_rewrite = True

            if not self._write_failed:
                logger.error("Failed to record {} in {}: {}", self._records, self._database.path, e)
                self._write_failed = True

            return False

        self._rewritten()
        return True

    def _write_pending(self, db: sqlite3.Connection, write: Callable[[sqlite3.Connection], object] | None) -> None:
        """Apply a write, or rewrite every record tracked if an earlier write failed. Requires the lock.

        Once the transaction commits, the caller calls _rewritten.
        """
        if self._needs_rewrite:
            self._rewrite(db)
        elif write is not None:
            _ = write(db)

    def _rewritten(self) -> None:
        """Note that the database matches the records tracked, once a transaction writing them has committed."""
        self._needs_rewrite = False

    @abstractmethod
    def _rewrite(self, db: sqlite3.Connection) -> None:
        """Replace this backend's stored records with the ones tracked. Requires the lock."""


def encode_factors(factors: list[int] | tuple[int, ...]) -> list[tuple[str, int]]:
    """Group factors into distinct factors with their multiplicity, as they are stored.

    Returns:
        list[tuple[str, int]]: Each distinct factor as decimal text with its multiplicity, smallest first.
    """
    return [(str(factor), count) for factor, count in sorted(Counter(factors).items())]


def decode_factors(rows: list[tuple[str, int]]) -> list[int]:
    """Expand stored factors and their multiplicities back into a list of factors.

    Returns:
        list[int]: Every factor, repeated as often as it divides, smallest first.
    """
    return sorted(int(factor) for factor, multiplicity in rows for _ in range(multiplicity))
