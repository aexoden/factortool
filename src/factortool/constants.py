# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2024 Jason Lynch <jason@aexoden.com>
"""Constants for factorization tool."""

from __future__ import annotations

# The smallest number with a prime factorization.
MIN_FACTORABLE = 2

# Below this, CADO-NFS has gaps in its default parameter files.
NFS_CADO_MIN_DIGITS = 57

# When overriding the automatic switch to SIQS below the crossover, older YAFU's polynomial selection was observed to
# stall indefinitely at 80 digits and below. YAFU built from git since commit 2ab4d17 (after the 3.1.9 release) runs
# SIQS instead below 81 digits, and its NFS works from there, but SIQS is about 5 times faster at these sizes, so
# there's no good reason to use NFS below the SIQS crossover anyway.
NFS_YAFU_MIN_DIGITS = 85

# Display names for the final factoring methods.
FINAL_METHOD_NAMES: dict[str, str] = {
    "siqs": "SIQS",
    "nfs_cado": "CADO-NFS",
    "nfs_yafu": "YAFU NFS",
}

# What the log and the dashboards call each method of factoring a run may run.
METHOD_NAMES: dict[str, str] = {
    "tf": "TF",
    "rho": "Rho",
    "pm1": "P-1",
    "ecm": "ECM",
    **FINAL_METHOD_NAMES,
}

# The parameters of the pretests run through YAFU, passed explicitly so that they are known whatever yafu.ini says:
# rho's limit on the gcds it takes on each polynomial, YAFU's default, and P-1's bounds, whose B1 is YAFU's default.
# YAFU calls rho's limit (-rhomax) its iterations, but it counts gcds, each taken after up to 256 iterations. P-1's B2
# is otherwise GMP-ECM's default, which isn't reported.
RHO_GCDS = 1000

# The polynomials YAFU's serial rho tries in turn, each until it has taken RHO_GCDS gcds, until one finds a factor. Its
# vectorized rho, in builds with AVX2 or AVX-512 since December 2026, runs more at once, each as far.
SERIAL_RHO_POLYNOMIALS = 3
PM1_B1 = 100_000
PM1_B2 = 10_000_000

# The B2 P-1 actually runs to with those bounds, as GMP-ECM 7 rounds B2 up to the end of its stage 2's last block,
# whatever the number, and that of GMP-ECM's P+1 stage 2, which YAFU's vectorized P±1 continues its bases with.
PM1_EFFECTIVE_B2 = 14_897_226
PP1_EFFECTIVE_B2 = 19_460_920

# The curves YAFU's AVX-ECM runs at once on each thread, rounding up a count that isn't a multiple.
AVX_ECM_CURVES_PER_THREAD = 8

# Maximum number of consecutive failures allowed for a tool before it is considered broken.
MAX_CONSECUTIVE_TOOL_FAILURES = 3

# The schedule of ECM: each level, a t-level, has the curves at its B1 that alone reach that t-level, the fewest whose
# expected factors of that many digits number at least one (chances.ecm_curve_chance), with GMP-ECM's default B2. A
# level run after others needs only the curves that bring their work up to its t-level. Each B1 minimizes the curves'
# cost, taken as B1 plus 3,000, the fixed part of a curve's cost (as fitted to runs of AVX-ECM and GMP-ECM on several
# machines, a curve's cost grows almost exactly with B1 from about 20,000), with B2 at GMP-ECM's unrounded aim, so that
# the B1s grow smoothly, and is rounded to three significant figures. The cost changes little within 30% of the B1, so
# the B2 that AVX-ECM chooses, which differs from size to size, hardly moves it. Trial factoring, rho and P-1 leave
# almost no factors below 12 digits, and a level below t15 would run in one batch of AVX-ECM, so the schedule starts
# there.
ECM_CURVES: dict[int, tuple[int, int]] = {
    15: (10, 6_610),
    16: (13, 8_180),
    17: (17, 10_300),
    18: (24, 13_200),
    19: (30, 17_100),
    20: (38, 22_000),
    21: (49, 28_100),
    22: (65, 36_200),
    23: (85, 46_900),
    24: (105, 61_000),
    25: (130, 80_300),
    26: (163, 106_000),
    27: (199, 139_000),
    28: (244, 183_000),
    29: (294, 240_000),
    30: (344, 314_000),
    31: (428, 414_000),
    32: (478, 539_000),
    33: (579, 702_000),
    34: (709, 911_000),
    35: (818, 1_180_000),
    36: (956, 1_530_000),
    37: (1139, 1_980_000),
    38: (1373, 2_550_000),
    39: (1575, 3_270_000),
    40: (1824, 4_190_000),
    41: (2147, 5_380_000),
    42: (2564, 6_850_000),
    43: (2904, 8_700_000),
    44: (3323, 11_100_000),
    45: (3904, 14_000_000),
    46: (4634, 17_600_000),
    47: (5225, 22_100_000),
    48: (5963, 27_800_000),
    49: (6920, 35_000_000),
    50: (8131, 43_800_000),
    51: (9620, 54_600_000),
    52: (11121, 68_100_000),
    53: (12611, 84_700_000),
    54: (14586, 105_000_000),
    55: (17024, 130_000_000),
    56: (18853, 162_000_000),
    57: (21292, 200_000_000),
    58: (24447, 247_000_000),
    59: (28366, 304_000_000),
    60: (33125, 373_000_000),
    61: (37858, 459_000_000),
    62: (42536, 562_000_000),
    63: (48704, 686_000_000),
    64: (56068, 840_000_000),
    65: (64741, 1_030_000_000),
    66: (73724, 1_250_000_000),
    67: (82445, 1_520_000_000),
    68: (93630, 1_850_000_000),
    69: (107222, 2_250_000_000),
    70: (123526, 2_730_000_000),
}

ECM_MIN_LEVEL = min(ECM_CURVES)

# The duration in seconds an automatically sized batch is sized for unless --target-duration says otherwise, which is
# also how long a job may take before it is given more CPUs unless max_job_duration says otherwise.
DEFAULT_TARGET_DURATION = 600.0

# The seconds a dashboard's recent figures cover, and so how long the numbers a session factored are kept for it.
DASHBOARD_RECENT = 3600.0
