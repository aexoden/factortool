# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2024 Jason Lynch <jason@aexoden.com>
"""Utility functions for factortool."""

from __future__ import annotations

import contextlib
import itertools
import math
import os
import shutil
import sys
import tempfile

from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Sequence

import gmpy2

from loguru import logger

# Trial factoring divides by every prime below this.
SMALL_PRIME_LIMIT = 10**6


@cache
def small_primes() -> tuple[int, ...]:
    """List the prime numbers below SMALL_PRIME_LIMIT, generating them on first use.

    Returns:
        tuple[int, ...]: Tuple of prime numbers below SMALL_PRIME_LIMIT, in ascending order.
    """
    primes: list[int] = []
    p = gmpy2.mpz(2)

    while p < SMALL_PRIME_LIMIT:
        primes.append(int(p))
        p = gmpy2.next_prime(p)

    return tuple(primes)


# The log levels that can be selected, from the most to the least verbose.
LogLevel = Literal["TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL"]

DEFAULT_LOG_LEVEL: LogLevel = "INFO"


# The width of a number truncated for display, including its digit count.
NUMBER_DISPLAY_WIDTH = 32


def format_number(n: int, *, truncate: bool = True) -> str:
    """Format a number for display, followed by its digit count.

    If truncate is True, a number that exceeds NUMBER_DISPLAY_WIDTH characters, including the digit count suffix, will
    be truncated in the middle.

    Returns:
        str: Formatted number string.
    """
    str_n = str(n)
    digits = len(str_n)
    suffix = f" <{digits}>"

    if truncate and digits + len(suffix) > NUMBER_DISPLAY_WIDTH:
        to_keep = NUMBER_DISPLAY_WIDTH - len("...") - len(suffix)
        left = math.ceil(to_keep / 2)
        right = to_keep - left

        return f"{str_n[:left]}...{str_n[-right:]}{suffix}"

    return f"{str_n}{suffix}"


def pluralize(count: int, singular: str, plural: str | None = None) -> str:
    """Choose the form of a word that agrees with a count. The plural defaults to the singular with an "s" appended.

    Returns:
        str: The singular if the count is one, and the plural otherwise.
    """
    if count == 1:
        return singular

    return plural if plural is not None else f"{singular}s"


def format_duration(seconds: float, *, whole: bool = False) -> str:
    """Format a time in its two largest units, "45s", "2m 05s" or "1h 05m", or a short one to three digits.

    Args:
        seconds: The time.
        whole: Whether to give a short time in whole seconds too, as for a clock that ticks once a second, rather
            than to three significant digits, as for a time measured.

    Returns:
        str: The time.
    """
    # Rounded to whole seconds, or with zero's sign dropped, as neither gives minus nothing.
    seconds = round(seconds) if whole else seconds + 0.0

    if seconds < 0:
        return f"-{format_duration(-seconds, whole=whole)}"

    if not whole and seconds < 10:  # ruff: ignore[magic-value-comparison] (Below which whole seconds lose too much)
        return f"{seconds:.3g}s"

    total = round(seconds)

    if total < 60:  # ruff: ignore[magic-value-comparison] (Seconds in a minute)
        return f"{total}s"

    if total < 3600:  # ruff: ignore[magic-value-comparison] (Seconds in an hour)
        return f"{total // 60}m {total % 60:02d}s"

    minutes = round(total / 60)

    return f"{minutes // 60}h {minutes % 60:02d}m"


def format_count(count: int, singular: str, plural: str | None = None) -> str:
    """Format a count followed by the form of a word that agrees with it, such as "1 number" or "2 numbers".

    Returns:
        str: The count and the word.
    """
    return f"{count} {pluralize(count, singular, plural)}"


def format_cpus(cpus: Sequence[int]) -> str:
    """Name CPUs by their place among a command's, given from zero but counted from one, consecutive ones as a range.

    Returns:
        str: The CPUs, "CPU 3" or "CPUs 3-4" (with an en dash), or "no CPU" for none, as no job should hold.
    """
    places = sorted(x + 1 for x in cpus)

    if not places:
        return "no CPU"

    if len(places) == 1:
        return f"CPU {places[0]}"

    if places == list(range(places[0], places[-1] + 1)):
        return f"CPUs {places[0]}\u2013{places[-1]}"

    return "CPUs " + ", ".join(str(x) for x in places)


@cache
def is_prime(n: int) -> bool:
    """Check if a number is prime using GMP's trial division, Baillie-PSW and Miller-Rabin tests.

    The result is certain for numbers below 2**64. Above that, there is no known composite counterexample.

    Only GMP versions of 6.2.0 and above include the BPSW portion of the test.

    Returns:
        bool: True if n is a probable prime, False otherwise.
    """
    return gmpy2.is_prime(n)


def perfect_root(n: int) -> tuple[int, int]:
    """Find the smallest integer root of a number, of which it is a power.

    Returns:
        tuple[int, int]: The root and its exponent, or the number itself and 1 if it isn't a perfect power.
    """
    root, exponent = n, 1

    while gmpy2.is_power(root):
        # A perfect power has an exact root of some exponent, so the search ends.
        for k in itertools.count(2):
            candidate, exact = gmpy2.iroot(root, k)

            if exact:
                root, exponent = int(candidate), exponent * k
                break

    return root, exponent


def log_factor_result(methods: Iterable[str], n: int, factors: list[int]) -> None:
    """Log the result of a factorization."""
    logger.info("{} -> {} = {}", ", ".join(methods), format_number(n), " * ".join(map(format_number, sorted(factors))))


# The format of log messages.
LOG_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <magenta>{elapsed}</magenta> | "
    "<level>{level: <8}</level> | <level>{message}</level>"
)


def setup_logger(level: LogLevel | None = None) -> None:
    """Send log messages at or above the given level to standard error, replacing any previous setup.

    The level defaults to DEFAULT_LOG_LEVEL.
    """
    _ = logger.configure(handlers=[{"sink": sys.stderr, "format": LOG_FORMAT, "level": level or DEFAULT_LOG_LEVEL}])


# Options in yafu.ini that represent file or directory paths.
YAFU_INI_PATH_OPTIONS = frozenset({"cado_dir", "convert_poly_path", "ecm_path", "ggnfs_dir"})


def rewrite_yafu_ini(ini_text: str, ini_dir: Path) -> str:
    """Rewrite relative path options in a yafu.ini file to still be valid from a different working directory.

    Returns:
        str: The rewritten ini text with updated relative paths.
    """
    lines: list[str] = []

    for line in ini_text.splitlines():
        key, separator, raw_value = line.partition("=")
        value = raw_value.strip()

        # Paths with an anchor are left alone, even on Windows.
        if separator and key.strip() in YAFU_INI_PATH_OPTIONS and value and not Path(value).anchor:
            # YAFU requires directory options to retain their trailing separator.
            trailing = os.sep if value.endswith(("/", "\\")) else ""
            lines.append(f"{key}={(ini_dir / value).resolve()}{trailing}")
        else:
            lines.append(line)

    return "\n".join(lines) + "\n"


def _place_yafu_ini(ini_path: Path, work_dir: Path) -> None:
    """Write a working-directory-independent copy of yafu.ini into a YAFU working directory.

    The ini is rewritten rather than symlinked because its relative path options are only meaningful in the original
    location.
    """
    try:
        ini_text = ini_path.read_text(encoding="utf-8")
    except OSError as e:
        logger.warning("Failed to read {}: {}. YAFU will use its built-in defaults", ini_path, e)
        return

    try:
        _ = (work_dir / "yafu.ini").write_text(rewrite_yafu_ini(ini_text, ini_path.parent), encoding="utf-8")
    except OSError as e:
        logger.warning("Failed to write yafu.ini in {}: {}. YAFU will use its built-in defaults", work_dir, e)


# The prefixes of the working directories each tool is given under work_path.
YAFU_WORK_DIR_PREFIX = "yafu-"
CADO_NFS_WORK_DIR_PREFIX = "cado-nfs-"

# Marks a working directory as one factortool created.
WORK_DIR_MARKER = ".factortool-work"


@contextlib.contextmanager
def get_work_dir(base_path: Path, ini_path: Path | None, prefix: str) -> Generator[Path]:
    """Provide an isolated working directory for a single YAFU or CADO-NFS invocation.

    YAFU writes session.log, factor.log, factor.json, siqs.dat and assorted NFS artifacts into its current working
    directory. Giving every invocation its own directory keeps those out of the YAFU installation and, because
    factortool can run several YAFU processes concurrently, prevents them from clobbering each other's files.

    CADO-NFS is pointed at the directory with --workdir, as it otherwise creates its own under the system temporary
    directory and leaves it behind whenever it fails or is killed. It doesn't need yafu.ini.

    Yields:
        Path: The working directory, removed once the context exits.

    Raises:
        OSError: If the directory cannot be created or marked as factortool's.
    """
    base_path.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=base_path, prefix=prefix) as name:
        work_dir = Path(name)
        (work_dir / WORK_DIR_MARKER).touch()

        if ini_path is not None and ini_path.is_file():
            _place_yafu_ini(ini_path, work_dir)

        yield work_dir


def remove_stale_work_dirs(base_path: Path) -> None:
    """Remove the working directories left behind by previous runs."""
    for prefix in (YAFU_WORK_DIR_PREFIX, CADO_NFS_WORK_DIR_PREFIX):
        for path in base_path.glob(f"{prefix}*"):
            if path.is_symlink() or path.is_junction() or not (path / WORK_DIR_MARKER).is_file():
                continue

            try:
                shutil.rmtree(path)
            except OSError as e:
                logger.warning("Failed to remove stale working directory {}: {}", path, e)
            else:
                logger.info("Removed stale working directory {}", path)
