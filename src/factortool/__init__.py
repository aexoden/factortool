# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2024 Jason Lynch <jason@aexoden.com>
# ruff:file-ignore[non-empty-init-module] (numpy's settings must be set before any module imports it)
"""A utility for factoring numbers, primarily for submission to FactorDB and mersenne.ca."""

from __future__ import annotations

import os

# The settings that limit the threads of each BLAS numpy may be built with: OpenBLAS, MKL, BLIS, and Apple's
# Accelerate. factortool's own numerical work is on matrices too small for threads to speed up, and their threads spin
# on every CPU, slowing it several times over and taking CPUs from the tools beside it.
BLAS_THREAD_SETTINGS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

# The setting by which numpy asks Linux to back each array of 4MiB or more with huge pages. Under the kernel's default
# defragmentation for such memory, each page of a new array then waits for memory to be compacted into a huge page, and
# on a machine whose memory another program has fragmented, though much of it is free, a fit that takes seconds took
# minutes.
HUGE_PAGE_SETTING = "NUMPY_MADVISE_HUGEPAGE"

# The value each setting is given. numpy and the libraries read them as they load, so they're set before anything
# imports numpy, here, which every module's import runs first, and so that tune's worker processes inherit them. A
# value already set is kept, unless it is empty, which the libraries take as unset and numpy can't read.
NUMPY_SETTINGS = {**dict.fromkeys(BLAS_THREAD_SETTINGS, "1"), HUGE_PAGE_SETTING: "0"}

for _setting, _value in NUMPY_SETTINGS.items():
    if not os.environ.get(_setting):
        os.environ[_setting] = _value
