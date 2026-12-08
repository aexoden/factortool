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

ECM_CURVES: dict[int, tuple[int, int]] = {
    2: (5, 340),
    3: (1, 437),
    4: (1, 560),
    5: (1, 719),
    6: (1, 922),
    7: (1, 1180),
    8: (1, 1520),
    9: (1, 1950),
    10: (1, 2500),
    11: (1, 3210),
    12: (3, 4110),
    13: (3, 5280),
    14: (3, 6770),
    15: (4, 8680),
    16: (6, 11100),
    17: (6, 14300),
    18: (8, 18300),
    19: (10, 23500),
    20: (13, 30200),
    21: (16, 38700),
    22: (21, 49700),
    23: (27, 63700),
    24: (34, 81800),
    25: (43, 105000),
    26: (54, 135000),
    27: (64, 173000),
    28: (78, 221000),
    29: (97, 284000),
    30: (111, 365000),
    31: (145, 468000),
    32: (169, 600000),
    33: (190, 770000),
    34: (224, 987000),
    35: (269, 1270000),
    36: (323, 1630000),
    37: (374, 2090000),
    38: (432, 2680000),
    39: (507, 3430000),
    40: (590, 4400000),
    41: (664, 5650000),
    42: (756, 7250000),
    43: (873, 9300000),
    44: (990, 11900000),
    45: (1136, 15300000),
    46: (1275, 19600000),
    47: (1460, 25200000),
    48: (1622, 32300000),
    49: (1775, 41500000),
    50: (1970, 53200000),
    51: (2152, 68200000),
    52: (2459, 87500000),
    53: (2571, 112000000),
    54: (3021, 144000000),
    55: (3264, 185000000),
    56: (3537, 237000000),
    57: (3835, 304000000),
    58: (4263, 390000000),
    59: (4770, 501000000),
    60: (5114, 642000000),
    61: (5514, 824000000),
    62: (6055, 1060000000),
    63: (6706, 1360000000),
    64: (7158, 1740000000),
    65: (7691, 2230000000),
    66: (8383, 2860000000),
    67: (8962, 3670000000),
    68: (9783, 4710000000),
    69: (10393, 6050000000),
    70: (11253, 7760000000),
}

ECM_MIN_LEVEL = min(ECM_CURVES)

# The duration in seconds an automatically sized batch is sized for unless --target-duration says otherwise, which is
# also how long a job may take before it is given more CPUs unless max_job_duration says otherwise.
DEFAULT_TARGET_DURATION = 600.0
