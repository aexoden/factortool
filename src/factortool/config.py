# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2024-2026 Jason Lynch <jason@aexoden.com>
"""Configuration for factorization tool."""

from __future__ import annotations

import os
import shutil
import sys

from pathlib import Path
from typing import Annotated, ClassVar, Literal, NamedTuple, cast

from loguru import logger
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PositiveInt,
    ValidationError,
    field_validator,
    model_validator,
)

from factortool.constants import DEFAULT_TARGET_DURATION, FINAL_METHOD_NAMES, NFS_CADO_MIN_DIGITS, NFS_YAFU_MIN_DIGITS
from factortool.exit_status import ExitStatus
from factortool.util import DEFAULT_LOG_LEVEL, LogLevel, pluralize


class YafuPaths(NamedTuple):
    """Paths needed for a yafu invocation."""

    binary: Path
    work: Path
    ini: Path


class FinalMethods(NamedTuple):
    """Settings that decide which final factoring methods (SIQS or NFS) may be used."""

    use_nfs_cado: bool
    use_nfs_yafu: bool

    def for_digits(self, digits: int) -> tuple[str, ...]:
        """Determine the final factoring methods eligible for a composite with the given digit count.

        SIQS is always eligible, and each NFS method from the smallest composite it takes, if it is enabled.

        Returns:
            tuple[str, ...]: The keys of the eligible methods.
        """
        eligible = {
            "siqs": True,
            "nfs_cado": self.use_nfs_cado and digits >= NFS_CADO_MIN_DIGITS,
            "nfs_yafu": self.use_nfs_yafu and digits >= NFS_YAFU_MIN_DIGITS,
        }

        return tuple(method for method in FINAL_METHOD_NAMES if eligible[method])


ASCII_RANGE = range(0x20, 0x7F)

# Settings that each named a state file, before the introduction of a unified state directory.
REMOVED_STATE_SETTINGS = {
    "assignment_state_path": "assignment_state.json",
    "batch_state_path": "batch_state.json",
    "pending_submissions_path": "pending_submissions.jsonl",
}

# Settings for logging in to FactorDB's web site, before the switch to its JSON-RPC API.
REMOVED_FACTORDB_SETTINGS = frozenset(
    {"factordb_password", "factordb_response_path", "factordb_session_path", "factordb_username"}
)

# Settings that were removed on their own, with what to do instead.
REMOVED_SETTINGS = {
    # It named the statistics file, which is no longer kept.
    "stats_path": (
        "Statistics are no longer kept, as the steps are chosen from the costs of the runs recorded in the state "
        "database. Remove the setting; the statistics file can be deleted."
    ),
    # It named the directory of each run's results file, before runs were recorded in the state database.
    "result_output_path": (
        "Results files are no longer written, as every factoring run and the factors it found are recorded in the "
        "state database instead. Remove the setting; any existing results files can be deleted or kept as they are."
    ),
    # It limited SIQS to composites below a size, before the final method was chosen from fitted costs.
    "max_siqs_digits": (
        "The final method is chosen from the costs fitted from tuning and production runs, and production explores "
        "another where it may be cheaper. Remove the setting."
    ),
}

# Settings that were renamed, with their new names.
RENAMED_SETTINGS = {
    "factordb_cooldown_period": "factordb_request_interval",
    "mersenne_ca_cooldown_period": "mersenne_ca_request_interval",
}

# The backends that can be selected.
BackendName = Literal["factordb", "mersenne_ca"]

# The factoring modes that can be selected.
FactoringMode = Literal["standard", "yafu"]

RequestInterval = Annotated[float, Field(ge=0, allow_inf_nan=False)]

JobDuration = Annotated[float, Field(gt=0, allow_inf_nan=False)]

Share = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


def _upper_if_str(value: object) -> object:
    """Convert a string to upper case, leaving any other value for validation to reject.

    Returns:
        object: The value, in upper case if it is a string.
    """
    return value.upper() if isinstance(value, str) else value


# Log levels are case-insensitive.
CaseInsensitiveLogLevel = Annotated[LogLevel, BeforeValidator(_upper_if_str)]


def _setting_names(data: object) -> set[str]:
    """Get the names of the settings in raw configuration data.

    Returns:
        set[str]: The data's string keys, or an empty set if the data isn't a dict.
    """
    if not isinstance(data, dict):
        return set()

    return {key for key in cast("dict[object, object]", data) if isinstance(key, str)}


def _is_executable_file(path: Path) -> bool:
    """Check if the given path is an executable file.

    Returns:
        bool: True if the path is an executable file, or on Windows, becomes one once an omitted extension is added.
    """
    return (path.is_file() and os.access(path, os.X_OK)) or shutil.which(path) is not None


class Config(BaseModel):
    """Configuration for factorization tool."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    # Required settings
    backend: BackendName
    max_threads: PositiveInt
    yafu_path: Path

    # Optional settings with defaults
    cado_nfs_path: Path | None = None
    # The share of a batch's expected CPU time that may be spent exploring uncertain costs (explore.Explorer).
    explore_share: Share = 0.05
    factordb_api_token: str = ""
    factordb_request_interval: RequestInterval = 1.0
    factoring_mode: FactoringMode = "standard"
    gimps_login: str = ""
    log_level: CaseInsensitiveLogLevel = DEFAULT_LOG_LEVEL
    # How long a job may take before it is given more CPUs (job_limit).
    max_job_duration: JobDuration | None = None
    mersenne_ca_request_interval: RequestInterval = 1.0
    state_path: Path = Path("state")
    theoretical_chances: bool = False
    use_nfs_cado: bool = False
    use_nfs_yafu: bool = False
    user_agent: str = ""
    work_path: Path = Path("work")
    yafu_ini_path: Path | None = None

    @model_validator(mode="before")
    @classmethod
    def reject_removed_settings(cls, data: object) -> object:
        """Reject no longer supported settings, explaining how to migrate them.

        Returns:
            object: The unmodified input data.

        Raises:
            ValueError: If any removed or renamed settings are present in the configuration.
        """
        settings = _setting_names(data)
        removed = sorted(settings & REMOVED_STATE_SETTINGS.keys())
        removed_factordb = sorted(settings & REMOVED_FACTORDB_SETTINGS)
        renamed = sorted(settings & RENAMED_SETTINGS.keys())
        messages: list[str] = []

        messages.extend(
            f"no longer supported: {setting}. {advice}"
            for setting, advice in REMOVED_SETTINGS.items()
            if setting in settings
        )

        if removed:
            messages.append(
                f"no longer supported: {', '.join(removed)}. State files now have fixed names in the state_path "
                f"directory ({', '.join(REMOVED_STATE_SETTINGS[key] for key in removed)}). Move the existing "
                "files there and remove the old settings."
            )

        if removed_factordb:
            messages.append(
                f"no longer supported: {', '.join(removed_factordb)}. FactorDB is now reached through its API, "
                "which needs no login, session or response files. Results are submitted as your account with "
                "factordb_api_token, found on your FactorDB account page. Remove the old settings."
            )

        if renamed:
            messages.append(
                f"no longer supported: {', '.join(renamed)}. Use "
                f"{', '.join(RENAMED_SETTINGS[key] for key in renamed)} instead, which "
                f"{pluralize(len(renamed), 'is', 'are')} the minimum time in seconds between requests to the "
                "service rather than the initial delay before a retry."
            )

        # Every kind of removed setting is reported at once, so that upgrading needs only one attempt.
        if messages:
            raise ValueError(" ".join(messages))

        return data

    @model_validator(mode="after")
    def validate_backend_credentials(self) -> Config:
        """Require the credentials the selected backend require.

        Returns:
            Config: The validated configuration object.

        Raises:
            ValueError: If the mersenne.ca backend is selected without a GIMPS login.
        """
        if self.backend == "mersenne_ca" and not self.gimps_login:
            msg = "the mersenne_ca backend requires gimps_login"
            raise ValueError(msg)

        return self

    @model_validator(mode="after")
    def validate_cado_nfs_path(self) -> Config:
        """Require the path to CADO-NFS when it is enabled, and use_nfs_cado when the path is given.

        Before use_nfs_cado, CADO-NFS was always used, so a path given without it may come from a configuration that
        expects CADO-NFS to be used.

        Returns:
            Config: The validated configuration object.

        Raises:
            ValueError: If CADO-NFS is enabled without a path to it, or a path is given without use_nfs_cado.
        """
        if self.use_nfs_cado and self.cado_nfs_path is None:
            msg = "use_nfs_cado requires cado_nfs_path"
            raise ValueError(msg)

        if self.cado_nfs_path is not None and "use_nfs_cado" not in self.model_fields_set:
            msg = (
                "cado_nfs_path requires use_nfs_cado, as CADO-NFS is no longer used just because its path is set. "
                "Set use_nfs_cado to true to keep using it, or to false to keep the path without using it."
            )
            raise ValueError(msg)

        return self

    @field_validator("user_agent")
    @classmethod
    def validate_user_agent(cls, value: str) -> str:
        """Require an empty override or printable ASCII header.

        Returns:
            str: The validated User-Agent string.

        Raises:
            ValueError: If the User-Agent is not empty and contains non-printable ASCII characters or leading/trailing
                whitespace.
        """
        if value and (value != value.strip() or any(ord(char) not in ASCII_RANGE for char in value)):
            msg = "user_agent must contain printable ASCII only, with no leading or trailing whitespace"
            raise ValueError(msg)

        return value

    def override(self, **settings: object) -> Config:
        """Override settings, typically with command-line options. A setting given as None is left unchanged.

        Returns:
            Config: The validated configuration with the overrides applied.

        Raises:
            ValidationError: If an override is invalid.
        """
        overrides = {key: value for key, value in settings.items() if value is not None}
        return Config.model_validate(self.model_dump() | overrides) if overrides else self

    @property
    def job_limit(self) -> float:
        """How long in seconds a job may take before it is given more CPUs: max_job_duration, or by default ten minutes.

        The default is DEFAULT_TARGET_DURATION, the default target duration, well within the hour a mersenne.ca
        assignment lasts.
        """
        return self.max_job_duration or DEFAULT_TARGET_DURATION

    @property
    def assignment_state_path(self) -> Path:
        """Path to the assignment state file earlier versions kept, which is imported into the state database."""
        return self.state_path / "assignment_state.json"

    @property
    def database_path(self) -> Path:
        """Path to the state database within the state directory."""
        return self.state_path / "factortool.db"

    @property
    def benchmark_work_path(self) -> Path:
        """Path to the benchmarks' own working directory within the working directory."""
        return self.work_path / "benchmark"

    @property
    def tune_work_path(self) -> Path:
        """Path to the tune command's own working directory within the working directory."""
        return self.work_path / "tune"

    @property
    def thread_benchmark_path(self) -> Path:
        """Path to the thread benchmark's measurements, kept within the state directory but apart from real work."""
        return self.state_path / "benchmark" / "threads.json"

    @property
    def batch_state_path(self) -> Path:
        """Path to the batch state file earlier versions kept, which is imported into the state database."""
        return self.state_path / "batch_state.json"

    @property
    def pending_submissions_path(self) -> Path:
        """Path to the pending submissions journal earlier versions kept, which is imported into the state database."""
        return self.state_path / "pending_submissions.jsonl"

    @property
    def tool_state_path(self) -> Path:
        """Path to the tool state file earlier versions kept, which is imported into the state database."""
        return self.state_path / "tool_state.json"

    @property
    def yafu_paths(self) -> YafuPaths:
        """Paths needed for a yafu invocation, with yafu.ini defaulting to the one beside the binary."""
        binary = self.yafu_path.absolute()
        ini = self.yafu_ini_path.absolute() if self.yafu_ini_path is not None else (binary.parent / "yafu.ini")
        return YafuPaths(binary=binary, work=self.work_path, ini=ini)

    @property
    def final_methods(self) -> FinalMethods:
        """Settings that decide which final factoring methods may be used."""
        return FinalMethods(self.use_nfs_cado, self.use_nfs_yafu)

    def find_tool_problems(self) -> list[str]:
        """Look for the external tools and files this configuration needs.

        Returns:
            list[str]: A description of each one that is missing or unusable.
        """
        problems: list[str] = []
        tools = {"yafu_path": self.yafu_path}

        if self.use_nfs_cado and self.cado_nfs_path is not None:
            tools["cado_nfs_path"] = self.cado_nfs_path

        for setting, path in sorted(tools.items()):
            if not _is_executable_file(path.absolute()):
                problems.append(f"{setting} ({path}) is not an executable file")

        if self.yafu_ini_path is not None and not self.yafu_ini_path.is_file():
            problems.append(f"yafu_ini_path ({self.yafu_ini_path}) is not a file")

        return problems


def read_config(path: Path) -> Config:
    """Read configuration from a JSON file.

    Returns:
        Config: The configuration object.
    """
    try:
        # Reading bytes leaves pydantic to report invalid UTF-8 as invalid JSON.
        config = Config.model_validate_json(path.read_bytes())
    except ValidationError as e:
        settings: dict[str, list[str]] = {"missing": [], "extra_forbidden": []}

        for error in e.errors():
            if error["type"] in settings and error["loc"]:
                settings[error["type"]].append(str(error["loc"][0]))

        missing, unrecognized = settings["missing"], sorted(settings["extra_forbidden"])

        if missing:
            logger.error(f"Configuration file {path} is missing required setting(s): {', '.join(missing)}")

        if unrecognized:
            logger.error(f"Configuration file {path} has unrecognized setting(s): {', '.join(unrecognized)}")

        if len(missing) + len(unrecognized) < e.error_count():
            logger.error(f"Error while processing configuration file: {e}")

        sys.exit(ExitStatus.INVALID_INPUT)

    return config


def load_config(path: Path, **overrides: object) -> Config:
    """Read configuration from a JSON file and override settings with command-line options.

    An override given as None leaves the setting unchanged.

    Returns:
        Config: The configuration object, with the overrides applied.
    """
    try:
        config = read_config(path)
    except OSError as e:
        logger.error("Unable to read configuration file {}: {}", path, e.strerror or e)
        sys.exit(ExitStatus.INVALID_INPUT)

    try:
        return config.override(**overrides)
    except ValidationError as e:
        for error in e.errors():
            # A model validator reports the problem without specifying which override caused it.
            if error["loc"]:
                option = f"--{error['loc'][0]}".replace("_", "-")
                logger.error("{} ({}) is invalid: {}", option, error["input"], error["msg"])
            else:
                reason = cast("object", error.get("ctx", {}).get("error", error["msg"]))
                logger.error("Configuration error with the given options: {}", reason)

        sys.exit(ExitStatus.INVALID_INPUT)
