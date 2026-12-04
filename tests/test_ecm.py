# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the parameters ECM runs with."""

from __future__ import annotations

import pytest

from factortool.ecm import gmp_ecm_default_b2


@pytest.mark.parametrize(
    ("b1", "b2"),
    [
        # As GMP-ECM 7 reports them with ecm -v: B1s of the schedule, including those whose last block ends on a
        # multiple of d2, and others drawn at random.
        (340, 12126),
        (2500, 186156),
        (11100, 1873422),
        (987000, 1045563762),
        (3000000, 5706890290),
        (68200000, 388138525330),
        (390000000, 4767885472366),
        (7760000000, 425332570462822),
        (1830, 147396),
        (36531, 10168632),
        (36019801, 192389627446),
        (6820021427, 315302948362722),
    ],
)
def test_gmp_ecms_default_b2_is_the_one_it_reports(b1: int, b2: int) -> None:
    """Test that the default B2 is the one GMP-ECM chooses, rounded up to the end of its stage 2's last block."""
    assert gmp_ecm_default_b2(b1) == b2
