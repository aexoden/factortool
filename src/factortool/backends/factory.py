# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Selection of the backend the configuration names."""

from __future__ import annotations

from typing import TYPE_CHECKING

from factortool.backends.factordb import FactorDB
from factortool.backends.mersenne_ca import MersenneCA

if TYPE_CHECKING:
    from factortool.backends.base import Backend
    from factortool.config import Config
    from factortool.database import StateDatabase
    from factortool.interrupt import InterruptState
    from factortool.runs import RunLog
    from factortool.stats import FactoringStats


def create_backend(
    config: Config,
    stats: FactoringStats,
    database: StateDatabase,
    interrupts: InterruptState,
    runs: RunLog | None = None,
) -> Backend:
    """Build the backend selected in the configuration.

    Returns:
        Backend: The configured backend.

    Raises:
        Interrupted: If an interrupt arrived while FactorDB verified the API token.
        PermanentHttpError: If FactorDB refused the API token.
        DatabaseError: If the state left by previous runs cannot be read.
    """
    if config.backend == "mersenne_ca":
        return MersenneCA(config, stats, database, interrupts, runs)

    return FactorDB(config, stats, database, interrupts, runs)
