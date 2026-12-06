# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the mersenne.ca Aliquot backend."""

from __future__ import annotations

from http import HTTPStatus
from typing import TYPE_CHECKING
from unittest.mock import Mock

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

import pytest
import requests

from loguru import logger

from factortool.backends.base import FetchCriteria, FetchedComposite, SubmitOutcome
from factortool.backends.mersenne_ca import MersenneCA, check_factorization, parse_assignments
from factortool.http import HttpClient, PermanentHttpError
from factortool.number import format_factorization
from factortool.progress import CompositeProgress
from factortool.submissions import Submission

from .helpers import make_config, make_model, make_number, state_database


@pytest.fixture
def mersenne_ca(tmp_path: Path) -> Iterator[MersenneCA]:
    """Create a mersenne.ca backend and always stop its submission worker.

    Yields:
        MersenneCA: The test backend.
    """
    config = make_config(
        gimps_login="tester",
        mersenne_ca_request_interval=0.0,
        state_path=tmp_path,
    )
    backend = MersenneCA(config, make_model(), state_database(config))

    try:
        yield backend
    finally:
        backend.close()


def test_backend_requires_a_gimps_login(tmp_path: Path) -> None:
    """Test that a configuration built without validation and lacking a GIMPS login is refused."""
    config = make_config(backend="mersenne_ca", gimps_login="tester", state_path=tmp_path)
    unvalidated = config.model_copy(update={"gimps_login": ""})

    with pytest.raises(ValueError, match="No GIMPS login is configured"):
        _ = MersenneCA(unvalidated, make_model(), state_database(unvalidated))


def test_check_factorization_accepts_a_consistent_factorization() -> None:
    """Test that factors that multiply back to the original number are accepted."""
    assert check_factorization(100, [2, 2, 5, 5])


def test_check_factorization_accepts_a_trailing_composite() -> None:
    """Test that a factorization ending with a composite is accepted."""
    assert check_factorization(100, [2, 2, 25])


def test_check_factorization_rejects_an_inconsistent_factorization() -> None:
    """Test that an inconsistent factorization is rejected, as has occasionally happened with YAFU."""
    assert not check_factorization(100, [2, 2, 5])
    assert not check_factorization(100, [3, 5, 7])
    assert not check_factorization(100, [])


def test_format_factorization_lists_every_factor() -> None:
    """Test that every factor is listed individually in the formatted factorization."""
    number = make_number(100)
    number.prime_factors = [2, 2, 5, 5]
    number.composite_factors = []

    assert format_factorization(number, "*") == "100=2*2*5*5"


def test_format_factorization_includes_trailing_composites() -> None:
    """Test that a trailing composite factor is included in the formatted factorization."""
    number = make_number(100)
    number.prime_factors = [2, 2]
    number.composite_factors = [25]

    assert format_factorization(number, "*") == "100=2*2*25"


@pytest.mark.parametrize(
    ("json_result", "json_error", "outcome"),
    [
        ({"status": "accepted"}, None, SubmitOutcome.ACCEPTED),
        ({"error": "submission rejected"}, None, SubmitOutcome.REJECTED),
        (["unexpected"], None, SubmitOutcome.FAILED),
        (None, ValueError("invalid JSON"), SubmitOutcome.FAILED),
    ],
    ids=["accepted", "rejected", "not-an-object", "malformed"],
)
def test_submit_reports_the_outcome_of_a_response(
    mersenne_ca: MersenneCA,
    monkeypatch: pytest.MonkeyPatch,
    json_result: object,
    json_error: ValueError | None,
    outcome: SubmitOutcome,
) -> None:
    """Test that only an error reported by the service is final, and a malformed response is worth another attempt."""
    submission = Submission(n=100, prime_factors=(2, 2, 5, 5), composite_factors=(), expires_at=0.0)
    response = Mock(spec_set=requests.Response, json=Mock(side_effect=json_error, return_value=json_result))
    request = Mock(return_value=response)
    monkeypatch.setattr(HttpClient, "request", request)

    assert mersenne_ca._submit_number(submission) is outcome
    assert request.call_args.kwargs["files"]["compositefactorization"] == (None, "100=2*2*5*5")


def test_submit_logs_a_warning_from_the_service(mersenne_ca: MersenneCA, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a warning in an otherwise accepted response is logged without changing the outcome."""
    submission = Submission(n=100, prime_factors=(2, 2, 5, 5), composite_factors=(), expires_at=0.0)
    response = Mock(spec_set=requests.Response, json=Mock(return_value={"warning": "already known"}))
    monkeypatch.setattr(HttpClient, "request", Mock(return_value=response))
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="WARNING")

    try:
        assert mersenne_ca._submit_number(submission) is SubmitOutcome.ACCEPTED
    finally:
        logger.remove(sink)

    assert messages == ["mersenne.ca reported a warning for 100 <3>: already known\n"]


def test_submit_leaves_a_request_error_for_another_attempt(
    mersenne_ca: MersenneCA, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test that a submission the service could not be asked about is worth another attempt."""
    submission = Submission(n=100, prime_factors=(2, 2, 5, 5), composite_factors=(), expires_at=0.0)
    monkeypatch.setattr(HttpClient, "request", Mock(side_effect=requests.RequestException("unreachable")))

    assert mersenne_ca._submit_number(submission) is SubmitOutcome.FAILED


def test_submit_keeps_a_refused_request_for_the_next_run(
    mersenne_ca: MersenneCA, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test that a request the service refuses outright is not taken as a verdict on the factorization in it."""
    submission = Submission(n=100, prime_factors=(2, 2, 5, 5), composite_factors=(), expires_at=0.0)
    monkeypatch.setattr(HttpClient, "request", Mock(side_effect=PermanentHttpError("HTTP 403")))

    assert mersenne_ca._submit_number(submission) is SubmitOutcome.DEFERRED


def test_method_not_allowed_is_not_retried(mersenne_ca: MersenneCA, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a 405 Method Not Allowed is a permanent error, unlike FactorDB's transient one."""
    submission = Submission(n=100, prime_factors=(2, 2, 5, 5), composite_factors=(), expires_at=0.0)
    not_allowed = requests.Response()
    not_allowed.status_code = HTTPStatus.METHOD_NOT_ALLOWED
    request = Mock(side_effect=[not_allowed])
    monkeypatch.setattr(mersenne_ca._http_client.session, "request", request)

    assert mersenne_ca._submit_number(submission) is SubmitOutcome.DEFERRED
    request.assert_called_once()


def test_submit_refuses_a_partial_factorization(mersenne_ca: MersenneCA, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a partial factorization, such as one left queued by an earlier version, is never sent."""
    submission = Submission(n=15015, prime_factors=(3, 5), composite_factors=(1001,), expires_at=0.0)
    request = Mock()
    monkeypatch.setattr(HttpClient, "request", request)

    assert mersenne_ca._submit_number(submission) is SubmitOutcome.REJECTED
    request.assert_not_called()


def test_submit_refuses_an_inconsistent_factorization(mersenne_ca: MersenneCA, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a factorization that does not multiply back to its number is never sent."""
    submission = Submission(n=100, prime_factors=(2, 2, 5), composite_factors=(), expires_at=0.0)
    request = Mock()
    monkeypatch.setattr(HttpClient, "request", request)

    assert mersenne_ca._submit_number(submission) is SubmitOutcome.REJECTED
    request.assert_not_called()


def test_fetch_requires_max_digits(mersenne_ca: MersenneCA) -> None:
    """Test that fetching without specifying a maximum digit count raises a ValueError."""
    with pytest.raises(ValueError, match="maximum digit count"):
        _ = mersenne_ca.fetch(FetchCriteria(count=3, min_digits=50))


def test_fetch_rejects_skip_count(mersenne_ca: MersenneCA) -> None:
    """Test that specifying a skip count raises a ValueError."""
    with pytest.raises(ValueError, match="skip count"):
        _ = mersenne_ca.fetch(FetchCriteria(count=3, min_digits=50, max_digits=60, skip_count=5, sequential=True))


def test_fetch_rejects_sequential_order(mersenne_ca: MersenneCA) -> None:
    """Test that asking for the smallest composites first raises a ValueError, as the service chooses the work."""
    with pytest.raises(ValueError, match="sequential"):
        _ = mersenne_ca.fetch(FetchCriteria(count=3, min_digits=50, max_digits=60, sequential=True))


def test_fetch_maps_criteria(mersenne_ca: MersenneCA, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that fetch criteria map to mersenne.ca query parameters, retrying transient failures indefinitely."""
    request = Mock(return_value=Mock(spec=requests.Response, text="999\n1001\n"))
    monkeypatch.setattr(HttpClient, "request", request)

    numbers = mersenne_ca.fetch(FetchCriteria(count=3, min_digits=2, max_digits=4))

    assert {number.n for number in numbers} == {999, 1001}
    request.assert_called_once_with(
        "GET",
        "https://www.mersenne.ca/aliquot/index.php",
        params={
            "composites_to_factor": 3,
            "min_digits": 2,
            "max_digits": 4,
            "return_pretest_ratio": 1,
            "gimps_login": "tester",
        },
        data=None,
        files=None,
        json=None,
        timeout=30.0,
        max_attempts=None,
        wait=mersenne_ca._fetch_wait,
    )


def test_assignments_are_read_with_their_pretest_ratio() -> None:
    """Test that a composite's pretest ratio, if it has one, is read as a t-level: the ratio times its digits."""
    # 0.3125 times 4 digits is exactly 1.25.
    assert parse_assignments("1001,0.3125\n  \n999\n1003,\n") == [
        FetchedComposite(1001, 1.25),
        FetchedComposite(999),
        FetchedComposite(1003),
    ]
    assert parse_assignments("") == []


@pytest.mark.parametrize("ratio", ["abc", "0", "-0.25", "nan", "inf", "1.5"])
def test_a_ratio_that_is_not_a_share_is_ignored(ratio: str) -> None:
    """Test that a pretest ratio that isn't above 0 and at most 1 is ignored with a warning, keeping the composite."""
    messages: list[str] = []
    handler = logger.add(messages.append, level="WARNING")

    try:
        assert parse_assignments(f"1001,{ratio}\n") == [FetchedComposite(1001)]
    finally:
        logger.remove(handler)

    assert len(messages) == 1
    assert "Ignoring the pretest ratio" in messages[0]


def test_a_line_that_does_not_start_with_a_composite_is_malformed() -> None:
    """Test that a response line without a decimal composite is rejected, as for a page of HTML."""
    with pytest.raises(ValueError, match="invalid literal"):
        _ = parse_assignments("<html>,0.3\n")


def test_fetch_keeps_the_reported_pretest_as_progress(mersenne_ca: MersenneCA, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that the t-level of a fetched composite is kept as its progress, its assignment's, and for the fit."""
    request = Mock(return_value=Mock(spec=requests.Response, text="1001,0.25\n999\n"))
    monkeypatch.setattr(HttpClient, "request", request)

    numbers = {number.n: number for number in mersenne_ca.fetch(FetchCriteria(count=2, min_digits=2, max_digits=4))}

    assert numbers[1001].progress == (CompositeProgress(n=1001, reported_t_level=1.0),)
    assert numbers[999].progress == ()

    assert mersenne_ca._assignments is not None
    assert {x.n: x.progress for x in mersenne_ca._assignments._assignments.values()} == {
        1001: (CompositeProgress(n=1001, reported_t_level=1.0),),
        999: (),
    }

    with mersenne_ca._database.transaction() as db:
        assert db.execute("SELECT backend, n, t_level FROM reported_pretests").fetchall() == [
            (mersenne_ca._config.backend, "1001", 1.0)
        ]
