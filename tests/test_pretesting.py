# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for what is known of a composite's factors, and the pretesting its backend's composites have had."""

from __future__ import annotations

import math

from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from factortool.database import StateDatabase

import numpy as np
import pytest

from factortool.chances import Pm1Method, YafuPretests, ecm_chance, pretest_chance
from factortool.constants import ECM_CURVES, ECM_MIN_LEVEL
from factortool.efficiency import EcmEfficiency
from factortool.pretesting import (
    DEPTHS,
    HALF_LIFE_COMPOSITES,
    FactorPosterior,
    Outcome,
    chain_points,
    depth_miss,
    factor_bins,
    fit_depth_weights,
    load_outcomes,
    outcome_likelihood,
    outcome_likelihoods,
    recency_weights,
    record_reported_pretests,
    t_level_miss,
    theoretical_weights,
)

NONE = DEPTHS.index("none")
FULL = DEPTHS.index("full")


def weights_of(**weights: float) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    """Give weights for the named depths, the rest having none.

    Returns:
        np.ndarray: The weights.
    """
    result = np.zeros(len(DEPTHS), dtype=np.float64)

    for depth, weight in weights.items():
        result[DEPTHS.index(depth)] = weight

    return result


def test_a_t_level_misses_a_factor_of_its_size_one_time_in_e() -> None:
    """Test that ECM to a t-level misses a factor of that many digits with a chance of 1/e, and smaller ones less."""
    miss = t_level_miss(30)

    assert miss[29] == pytest.approx(math.exp(-1), rel=0.05)
    assert miss[19] < 1e-3 < miss[29] < miss[39]


def test_each_depth_includes_trial_factoring_but_none() -> None:
    """Test that every depth but none has trial factored, and full pretesting goes as deep as its share of digits."""
    assert list(depth_miss("none", 100)[:6]) == [1.0] * 6
    assert list(depth_miss("tf", 100)[:6]) == [0.0] * 6
    assert depth_miss("full", 100) == pytest.approx((1 - pretest_chance("tf")) * t_level_miss(31))


def test_trial_factoring_usually_splits_an_untested_composite() -> None:
    """Test that trial factoring usually finds a factor of an untested composite, but never of a pretested one."""
    untested = FactorPosterior.fresh(60, theoretical_weights())
    pretested = FactorPosterior.fresh(60, weights_of(tf=1.0))

    assert 0.9 < untested.split_chance(pretest_chance("tf")) < 0.99
    assert pretested.split_chance(pretest_chance("tf")) == pytest.approx(0.0)


def test_work_that_misses_makes_deep_pretesting_likelier() -> None:
    """Test that work finding nothing shifts the weight towards the depths that would have left nothing to find."""
    posterior = FactorPosterior.fresh(80, weights_of(none=0.5, full=0.5))

    after = posterior.after_miss(1 - pretest_chance("tf")).after_miss(1 - pretest_chance("pm1"))

    assert after.weights[FULL] > 0.9
    assert after.weights.sum() == pytest.approx(1.0)


def test_the_chance_of_finding_a_factor_is_shared_among_its_sizes() -> None:
    """Test that the chance a factor is found of each size and depth sums to the chance one is found."""
    posterior = FactorPosterior.fresh(70, weights_of(none=0.3, t25=0.7)).after_miss(1 - pretest_chance("tf"))
    curves, b1 = ECM_CURVES[25]
    detect = ecm_chance(b1, None, curves)

    found = posterior.found(detect)

    assert found.sum() == pytest.approx(posterior.split_chance(detect))
    assert found.shape == (len(DEPTHS), factor_bins(70))
    assert 0 < posterior.split_chance(detect) < 1


def test_a_chains_points_are_those_of_its_steps_one_at_a_time() -> None:
    """Test that a chain's points, worked out at once, are those of updating the posterior after each step in turn.

    A depth of negligible weight is left out of them, and changes nothing.
    """
    weights = weights_of(none=0.3, t20=0.5, full=0.2 - 1e-14)
    weights[DEPTHS.index("t40")] = 1e-14
    posterior = FactorPosterior.fresh(80, weights)
    steps = [
        pretest_chance("tf"),
        pretest_chance("pm1"),
        *(ecm_chance(ECM_CURVES[x][1], None, 20) for x in (15, 25, 30)),
    ]
    detects = np.stack(steps)
    kept = [i for i, depth in enumerate(DEPTHS) if depth in {"none", "t20", "full"}]

    points = chain_points(posterior, detects)
    batched = chain_points(posterior, np.stack([detects, detects[::-1]]))
    current = posterior

    for i, detect in enumerate(steps):
        assert points.splits[i] == pytest.approx(current.split_chance(detect), rel=1e-9)
        assert points.found[i] == pytest.approx(current.found(detect)[kept], rel=1e-9, abs=1e-15)
        assert points.left[i] == pytest.approx(np.cumsum(current.expected * (1 - detect[:40]), axis=1)[kept])
        current = current.after_miss(1 - detect)

    assert batched.splits[0] == pytest.approx(points.splits)
    assert batched.splits[1] == pytest.approx(chain_points(posterior, detects[::-1]).splits)


def test_the_smallest_factor_found_is_split_exactly_among_its_sizes() -> None:
    """Test that the smallest factor found falls in a bin where one is found and none below it, exactly."""
    found = FactorPosterior.fresh(60, theoretical_weights()).found(pretest_chance("tf"))

    # By Mertens, the factors expected below 10, of two digits, and of up to 30 digits in all.
    one, two = 1 / 2 + 1 / 3 + 1 / 5 + 1 / 7, math.log(2)
    before = -math.expm1(-(one + math.log(30)))

    assert found[NONE, :2] == pytest.approx([-math.expm1(-one) / before, math.exp(-one) * -math.expm1(-two) / before])


def test_only_the_latest_composites_are_read(database: StateDatabase, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that only as many of a backend's latest composites are read as the fit can use."""
    monkeypatch.setattr("factortool.pretesting.MAX_OUTCOMES", 2, raising=True)
    session = add_session(database, "factordb")

    for n in (10**20 + 1, 10**21 + 1, 10**22 + 1):
        add_run(database, session, "tf", n)

    assert [x.digits for x in load_outcomes(database, "factordb", EcmEfficiency())] == [22, 23]


def test_outcomes_are_explained_by_the_depths_that_allow_them() -> None:
    """Test that trial factoring finding a factor rules out every depth that had trial factoring.

    The factor found is also the smallest, so trial factoring found none of the smaller sizes, as it would have.
    """
    likelihood = outcome_likelihood(Outcome(60, (1 - pretest_chance("tf"),), found_digits=3))
    # By Mertens, the factors expected below 10 and of two digits, and of three.
    smaller = math.exp(-(1 / 2 + 1 / 3 + 1 / 5 + 1 / 7) - math.log(2))

    assert likelihood[NONE] == pytest.approx(smaller * -math.expm1(-math.log(3 / 2)), rel=0.1)
    assert not likelihood[1:].any()


def test_the_fit_follows_the_outcomes() -> None:
    """Test that the fitted weights move to the depths that explain what the work showed."""
    tf, pm1 = 1 - pretest_chance("tf"), 1 - pretest_chance("pm1")
    untested = [Outcome(60, (tf,), found_digits=3)] * 200
    pretested = [Outcome(60, (tf, pm1), smallest_digits=30)] * 200

    assert fit_depth_weights(untested)[NONE] > 0.95
    assert fit_depth_weights(pretested)[NONE] < 0.05
    assert 0.3 < fit_depth_weights(untested + pretested)[NONE] < 0.7


def test_without_outcomes_the_fit_is_theory() -> None:
    """Test that a backend with no outcomes is taken to give composites with no pretesting."""
    assert list(fit_depth_weights([])) == list(theoretical_weights())


def test_recent_outcomes_weigh_more() -> None:
    """Test that an outcome's weight halves every half-life of composites after it."""
    weights = recency_weights(HALF_LIFE_COMPOSITES + 1)

    assert weights[-1] == pytest.approx(1.0)
    assert weights[0] == pytest.approx(0.5)


def add_run(
    database: StateDatabase,
    session: int,
    method: str,
    n: int,
    *,
    fresh: int | None = 1,
    factors: tuple[int, ...] = (),
    b1: int | None = None,
    curves: int | None = None,
    engine: str | None = None,
    rescue: bool = False,
    outcome: str | None = None,
) -> None:
    """Record a production run that split its composite into the given factors, or found none, unless told otherwise."""
    with database.transaction() as db:
        cursor = db.execute(
            "INSERT INTO runs (session_id, method, n, digits, started_at, wall_time, threads, outcome, ecm_b1, "
            "ecm_curves, ecm_stage1_engine, fresh, rescue) VALUES (?, ?, ?, ?, 0, 1, 1, ?, ?, ?, ?, ?, ?)",
            (
                session,
                method,
                str(n),
                len(str(n)),
                outcome or ("split" if factors else "no_factor"),
                b1,
                curves,
                engine,
                fresh,
                int(rescue),
            ),
        )
        _ = db.executemany(
            "INSERT INTO run_factors (run_id, factor, multiplicity) VALUES (?, ?, 1)",
            [(cursor.lastrowid, str(f)) for f in factors],
        )


def add_session(
    database: StateDatabase,
    backend: str,
    mode: str = "standard",
    rho_polynomials: int | None = None,
    pm1: Pm1Method | None = None,
) -> int:
    """Record a session of a backend, whose YAFU may have reported how it runs rho and P-1.

    Returns:
        int: The session's id.
    """
    with database.transaction() as db:
        cursor = db.execute(
            "INSERT INTO sessions (started_at, backend, factoring_mode, rho_polynomials, pm1_vector_bases, "
            "pm1_stage2_bases, pm1_b2) VALUES (0, ?, ?, ?, ?, ?, ?)",
            (backend, mode, rho_polynomials, *(pm1 or (None, None, None))),
        )

    assert cursor.lastrowid is not None

    return cursor.lastrowid


def test_outcomes_are_read_for_each_fresh_composite_of_the_backend(database: StateDatabase) -> None:
    """Test that each fresh composite's work is read up to the run that split it, in the order they came."""
    session = add_session(database, "factordb")
    other = add_session(database, "mersenne_ca")
    yafu = add_session(database, "factordb", "yafu")
    a, b, c, d = 10**20 + 1, 10**30 + 3, 10**40 + 7, 10**25 + 9
    curves, b1 = ECM_CURVES[ECM_MIN_LEVEL]

    add_run(database, session, "tf", a, factors=(73, a // 73))
    add_run(database, session, "tf", b)
    add_run(database, session, "ecm", b, b1=b1, curves=curves, factors=(10**5 + 3, b // (10**5 + 3)))
    add_run(database, session, "rho", b // (10**5 + 3), fresh=0)
    add_run(database, session, "tf", c)
    add_run(database, session, "siqs", c, factors=(10**19 + 7, c // (10**19 + 7)))
    add_run(database, session, "rho", d, fresh=None)
    add_run(database, other, "tf", a)
    add_run(database, yafu, "yafu", a, factors=(73, a // 73))

    outcomes = load_outcomes(database, "factordb", EcmEfficiency())

    assert [(x.digits, len(x.misses), x.found_digits, x.smallest_digits) for x in outcomes] == [
        (21, 1, 2, None),
        (31, 2, 6, None),
        (41, 1, None, 20),
    ]
    assert outcomes[1].misses[1] == pytest.approx(1 - ecm_chance(b1, None, curves))


def test_a_composite_finished_by_factor_after_a_runaway_has_no_outcome(database: StateDatabase) -> None:
    """Test that a composite standard mode finished with YAFU's factor(), as a tool ran away on it, is left out.

    Its work is unlike other composites', which neither its pretests nor factor()'s split should be taken to show. So
    is one that ECM found smooth, whether or not factor() has run on it yet.
    """
    session = add_session(database, "factordb")
    a, b, c = 10**20 + 1, 10**30 + 3, 10**25 + 9
    curves, b1 = ECM_CURVES[ECM_MIN_LEVEL]

    add_run(database, session, "tf", a)
    add_run(database, session, "ecm", a, b1=b1, curves=curves)
    add_run(database, session, "yafu", a, factors=(10**5 + 3, a // (10**5 + 3)), rescue=True)
    add_run(database, session, "tf", c)
    add_run(database, session, "ecm", c, b1=b1, curves=curves, outcome="smooth")
    add_run(database, session, "tf", b)
    add_run(database, session, "siqs", b, factors=(10**15 + 37, b // (10**15 + 37)))

    outcomes = load_outcomes(database, "factordb", EcmEfficiency())

    assert [(x.digits, len(x.misses), x.smallest_digits) for x in outcomes] == [(31, 1, 15)]


def test_outcomes_likelihoods_together_are_each_ones_own() -> None:
    """Test that the likelihoods of outcomes of mixed sizes and kinds worked out together are those of each alone."""
    tf, pm1 = 1 - pretest_chance("tf"), 1 - pretest_chance("pm1")
    outcomes = [
        Outcome(60, (tf, pm1), found_digits=8),
        Outcome(40, (tf,), smallest_digits=12),
        Outcome(60, (tf, pm1)),
        Outcome(60, (t_level_miss(20.0), tf), smallest_digits=25),
        Outcome(40, (tf, pm1), found_digits=1),
        Outcome(61, (pm1,), found_digits=40),
        Outcome(60, (tf,), smallest_digits=1),
    ]

    together = outcome_likelihoods(outcomes)

    for row, outcome in zip(cast("list[list[float]]", together.tolist()), outcomes, strict=True):
        assert row == pytest.approx(list(outcome_likelihood(outcome)), rel=1e-12, abs=1e-300)


def reference_likelihood(outcome: Outcome) -> list[float]:
    """Give an outcome's likelihood by depth as the model states it, one size bin at a time.

    The factors of each bin are Poisson, those expected after some runs being those before times each run's chance of
    missing one. The work missed every factor, but for a factor of found_digits the last run found, with none smaller.
    A smallest factor shown means none below its bin and at least one in it. The chance is then over the chance of any.

    Returns:
        list[float]: The likelihoods, by depth.
    """
    expected = FactorPosterior.fresh(outcome.digits, theoretical_weights()).expected
    bins = factor_bins(outcome.digits)
    misses = [cast("list[float]", miss.tolist()) for miss in outcome.misses]
    runs = misses[:-1] if outcome.found_digits is not None else misses
    missed = [math.prod(miss[b] for miss in runs) for b in range(bins)]
    likelihoods: list[float] = []

    for row in cast("list[list[float]]", expected.tolist()):
        left = [row[b] * missed[b] for b in range(bins)]
        detected = sum(row) - sum(left)

        if outcome.found_digits is not None:
            last = [1 - misses[-1][b] for b in range(bins)]
            f = min(outcome.found_digits, bins) - 1
            chance = math.exp(-detected - sum(left[b] * last[b] for b in range(f))) * -math.expm1(-left[f] * last[f])
        elif outcome.smallest_digits is not None:
            s = min(outcome.smallest_digits, bins) - 1
            chance = math.exp(-sum(row[:s]) - sum(row[b] - left[b] for b in range(s, bins))) * -math.expm1(-left[s])
        else:
            chance = math.exp(-detected) * -math.expm1(-sum(left))

        composite = -math.expm1(-sum(row))
        likelihoods.append(chance / composite if composite > 0 else 0.0)

    return likelihoods


def test_outcome_likelihoods_are_the_models_bin_by_bin() -> None:
    """Test that the likelihoods worked out over every size bin at once are the model's, bin by bin, for each kind."""
    tf, pm1 = 1 - pretest_chance("tf"), 1 - pretest_chance("pm1")
    curves, b1 = ECM_CURVES[25]
    ecm = 1 - ecm_chance(b1, None, curves)
    outcomes = [
        Outcome(73, (tf, pm1, ecm)),
        Outcome(73, (tf, pm1, ecm), found_digits=24),
        Outcome(73, (tf,), found_digits=4),
        Outcome(73, (tf, pm1, ecm), smallest_digits=30),
        Outcome(73, (tf, pm1), smallest_digits=60),
        Outcome(41, (tf, ecm), smallest_digits=21),
        Outcome(41, (tf, pm1, ecm), found_digits=12),
        Outcome(41, (pm1,)),
        # The first and last size bins, and sizes beyond the bins, which are taken as the last.
        Outcome(73, (tf, pm1, ecm), found_digits=1),
        Outcome(73, (tf, pm1, ecm), found_digits=factor_bins(73)),
        Outcome(73, (tf, pm1, ecm), found_digits=factor_bins(73) + 5),
        Outcome(41, (tf,), smallest_digits=1),
        Outcome(41, (tf, ecm), smallest_digits=factor_bins(41)),
        Outcome(41, (tf, ecm), smallest_digits=factor_bins(41) + 5),
    ]

    likelihoods = cast("list[list[float]]", outcome_likelihoods(outcomes).tolist())

    for row, outcome in zip(likelihoods, outcomes, strict=True):
        assert row == pytest.approx(reference_likelihood(outcome), rel=1e-12, abs=1e-300)


def test_runs_of_ecm_miss_with_their_own_engines_efficiency(database: StateDatabase) -> None:
    """Test that runs of ECM of one B1 and curves on different engines each miss as their engines' efficiency says."""
    session = add_session(database, "factordb")
    curves, b1 = ECM_CURVES[ECM_MIN_LEVEL]
    efficiency = EcmEfficiency(by_engines={("avx-ecm", None): 1.5, ("gmp-ecm", None): 0.5})
    numbers = (10**30 + 3, 10**30 + 7, 10**30 + 9)

    for n, engine in zip(numbers, ("avx-ecm", "gmp-ecm", "avx-ecm"), strict=True):
        add_run(database, session, "ecm", n, b1=b1, curves=curves, engine=engine)

    avx, gmp, again = (outcome.misses[0] for outcome in load_outcomes(database, "factordb", efficiency))

    assert avx == pytest.approx(1 - ecm_chance(b1, None, curves, 1.5))
    assert gmp == pytest.approx(1 - ecm_chance(b1, None, curves, 0.5))
    assert again is avx
    assert not avx.flags.writeable


def test_the_pretesting_a_backend_reported_comes_before_the_work(database: StateDatabase) -> None:
    """Test that a t-level a backend reported for a composite is read as work that missed before factortool's."""
    session = add_session(database, "mersenne_ca")
    a, b = 10**20 + 1, 10**30 + 3
    add_run(database, session, "tf", a)
    add_run(database, session, "tf", b)
    record_reported_pretests(database, "mersenne_ca", {a: 15.5})
    record_reported_pretests(database, "mersenne_ca", {a: 20.0, b: 25.0})
    record_reported_pretests(database, "factordb", {b: 30.0})

    first, second = load_outcomes(database, "mersenne_ca", EcmEfficiency())

    # The first t-level reported is kept.
    assert len(first.misses) == 2
    assert first.misses[0] == pytest.approx(t_level_miss(15.5))
    assert first.misses[1] == pytest.approx(1 - pretest_chance("tf"))
    assert len(second.misses) == 2
    assert second.misses[0] == pytest.approx(t_level_miss(25.0))


def test_another_backends_reported_pretest_is_not_read(database: StateDatabase) -> None:
    """Test that a t-level one backend reported isn't read for another, which didn't report it and fits it as such."""
    session = add_session(database, "factordb")
    n = 10**20 + 1
    add_run(database, session, "tf", n)
    record_reported_pretests(database, "mersenne_ca", {n: 15.5})

    (outcome,) = load_outcomes(database, "factordb", EcmEfficiency())

    assert len(outcome.misses) == 1


def test_rho_missed_with_the_polynomials_its_session_ran(database: StateDatabase) -> None:
    """Test that a run of rho missed as its session's YAFU's rho does, or its serial rho's, where that is unknown."""
    vector = add_session(database, "factordb", rho_polynomials=8)
    unknown = add_session(database, "factordb")
    add_run(database, vector, "rho", 10**30 + 3)
    add_run(database, unknown, "rho", 10**40 + 7)

    first, second = load_outcomes(database, "factordb", EcmEfficiency())

    assert first.misses[0] == pytest.approx(1 - pretest_chance("rho", YafuPretests(rho_polynomials=8)))
    assert second.misses[0] == pytest.approx(1 - pretest_chance("rho"))
    assert first.misses[0][11] < second.misses[0][11]


def test_p_1_missed_as_its_session_ran_it(database: StateDatabase) -> None:
    """Test that a run of P-1 missed as its session's YAFU's P-1 does, or GMP-ECM's, where that is unknown."""
    pm1 = Pm1Method(8, 2, 19_460_920)
    vector = add_session(database, "factordb", pm1=pm1)
    unknown = add_session(database, "factordb")
    add_run(database, vector, "pm1", 10**30 + 3)
    add_run(database, unknown, "pm1", 10**40 + 7)

    first, second = load_outcomes(database, "factordb", EcmEfficiency())

    assert first.misses[0] == pytest.approx(1 - pretest_chance("pm1", YafuPretests(pm1=pm1)))
    assert second.misses[0] == pytest.approx(1 - pretest_chance("pm1"))
    assert first.misses[0][11] < second.misses[0][11]


def test_unsplit_composites_end_without_a_find(database: StateDatabase) -> None:
    """Test that a composite whose work found nothing yet is read with the work alone."""
    session = add_session(database, "factordb")
    add_run(database, session, "tf", 10**20 + 1)
    add_run(database, session, "pm1", 10**20 + 1)

    assert [
        (x.digits, len(x.misses), x.found_digits) for x in load_outcomes(database, "factordb", EcmEfficiency())
    ] == [(21, 2, None)]


def test_a_run_of_ecm_that_found_a_factor_is_split_at_its_last_batch(database: StateDatabase) -> None:
    """Test that the curves a stopped run of ECM ran before the batch that found its factor count as missing it."""
    session = add_session(database, "factordb")
    n = 10**30 + 3
    p = 10**5 + 3
    curves, b1 = ECM_CURVES[ECM_MIN_LEVEL]
    add_run(database, session, "ecm", n, b1=b1, curves=curves + 4, engine="gmp-ecm", factors=(p, n // p))

    (outcome,) = load_outcomes(database, "factordb", EcmEfficiency())

    assert len(outcome.misses) == 2
    assert outcome.misses[0] == pytest.approx(1 - ecm_chance(b1, None, curves + 3))
    assert outcome.misses[1] == pytest.approx(1 - ecm_chance(b1, None, 1))


def test_the_smallest_factor_had_to_be_missed_by_the_work() -> None:
    """Test that a smallest factor the work could easily have found is less likely than one beyond its reach."""
    curves, b1 = ECM_CURVES[30]
    reach = 1 - ecm_chance(b1, None, curves)
    within = outcome_likelihood(Outcome(60, (reach,), smallest_digits=20))
    beyond = outcome_likelihood(Outcome(60, (reach,), smallest_digits=30))

    assert within[NONE] / beyond[NONE] < 1
