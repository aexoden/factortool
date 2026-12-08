# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2024 Jason Lynch <jason@aexoden.com>
# ruff:file-ignore[non-empty-init-module] (The BLAS settings must be set before any module imports numpy)
"""A utility for factoring numbers, primarily for submission to FactorDB and mersenne.ca."""

from __future__ import annotations

import os

# The settings that limit the threads of each BLAS numpy may be built with: OpenBLAS, MKL, BLIS, and Apple's
# Accelerate. factortool's own numerical work is on matrices too small for threads to speed up, and their threads spin
# on every CPU, slowing it several times over and taking CPUs from the tools beside it. Each library reads its setting
# as it loads, so they're set before anything imports numpy, here, which every module's import runs first, and so
# that tune's worker processes inherit them. A value already set is kept, unless it is empty, which the libraries take
# as unset.
BLAS_THREAD_SETTINGS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

for _setting in BLAS_THREAD_SETTINGS:
    if not os.environ.get(_setting):
        os.environ[_setting] = "1"
