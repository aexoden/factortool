# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for generic backend behavior and FactorDB."""

from __future__ import annotations

import math
import sys
import threading
import time

from http import HTTPStatus
from typing import TYPE_CHECKING, ClassVar, cast, override
from unittest.mock import Mock, call

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
    from pathlib import Path

import pytest
import requests

from loguru import logger

from factortool.assignments import Assignment, AssignmentStore, read_assignments
from factortool.backends.base import (
    NO_WORK_DELAY,
    SUBMIT_ATTEMPTS,
    Backend,
    BaseBackend,
    FetchCriteria,
    QueuedSubmission,
    SubmitOutcome,
)
from factortool.backends.factordb import (
    API_URL,
    DOWNLOAD_TIMEOUT,
    MAX_DOWNLOAD_COUNT,
    MAX_LIST_COUNT,
    REJECTED_FACTORS_ERROR,
    FactorDB,
    RpcError,
    parse_rpc_batch,
    rpc_result,
)
from factortool.backends.factory import create_backend
from factortool.backends.mersenne_ca import MersenneCA
from factortool.constants import ECM_CURVES, ECM_MIN_LEVEL
from factortool.database import DatabaseError
from factortool.engine import EngineStatus, FactorEngine
from factortool.http import HttpClient, PermanentHttpError, build_user_agent
from factortool.interrupt import ABORT, POLL_INTERVAL, Interrupted, InterruptState
from factortool.model import FactoringModel
from factortool.number import EcmRun, Number, Outcome
from factortool.progress import CompositeProgress, EcmWork
from factortool.runs import RunLog, SessionInfo, start_session
from factortool.submissions import Submission, SubmissionStore

if TYPE_CHECKING:
    from factortool.config import BackendName, Config

from .helpers import FinishingModel, ecm_to, fake_time, make_config, schedule_work, state_database


class FakeBackend(BaseBackend):
    """Minimal backend serving canned fetch responses and recording submissions."""

    name: ClassVar[str] = "Fake"
    assigns_work: bool = False

    def __init__(self, config: Config, model: FactoringModel, responses: Iterable[str | Exception]) -> None:
        """Initialize the fake backend with the fetch responses to return in order."""
        self.responses: Iterator[str | Exception] = iter(responses)
        self.requested: list[int] = []
        self.submitted: list[int] = []
        self.outcomes: dict[int, list[SubmitOutcome]] = {}
        super().__init__(config, model, state_database(config), 1.0, "")
        self._start_submitting()

    @override
    def _request_composites(self, criteria: FetchCriteria) -> list[int]:
        self.requested.append(criteria.count)
        response = next(self.responses)

        if isinstance(response, Exception):
            raise response

        return [int(line) for line in response.split()]

    @override
    def _submit_number(self, submission: Submission) -> SubmitOutcome:
        self.submitted.append(submission.n)

        outcomes = self.outcomes.get(submission.n)
        return outcomes.pop(0) if outcomes else SubmitOutcome.ACCEPTED


class RefusingBackend(FakeBackend):
    """A fake backend whose service refuses every submission request outright."""

    @override
    def _submit_number(self, submission: Submission) -> SubmitOutcome:
        self.submitted.append(submission.n)
        return SubmitOutcome.DEFERRED


class UnreachableBackend(FakeBackend):
    """A fake backend whose service never answers a submission."""

    @override
    def _submit_number(self, submission: Submission) -> SubmitOutcome:
        self.submitted.append(submission.n)

        while not self._submission_wait(0.01):
            pass

        raise Interrupted


@pytest.fixture
def sleep(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Record sleeps instead of sleeping, in the modules that sleep on a backend's behalf.

    Returns:
        Mock: The recording sleep mock.
    """
    sleep = Mock()
    monkeypatch.setattr("factortool.http.time", fake_time(sleep=sleep))
    monkeypatch.setattr("factortool.interrupt.time", fake_time(sleep=sleep))
    return sleep


@pytest.fixture
def retry_wait(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Record the waits before another attempt at a submission instead of waiting, never abandoning it.

    Returns:
        Mock: The recording wait mock.
    """
    retry_wait = Mock(return_value=False)
    monkeypatch.setattr(BaseBackend, "_submission_wait", retry_wait)
    return retry_wait


@pytest.fixture
def wait(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Record interruptible waits, including those before another attempt at a fetch, instead of waiting.

    No wait reports that an interrupt arrived or a submission request was refused.

    Returns:
        Mock: The recording wait mock.
    """
    wait = Mock(return_value=False)
    monkeypatch.setattr(InterruptState, "wait", wait)
    monkeypatch.setattr(BaseBackend, "_fetch_wait", wait)
    return wait


def parse_rpc_responses(body: object, count: int) -> list[object]:
    """Extract the results of a batch JSON-RPC response in request order, as FactorDB's calls do.

    Returns:
        list[object]: The result of each call.
    """
    return [rpc_result(response) for response in parse_rpc_batch(body, count)]


def make_fake_backend(config: Config, responses: Iterable[str | Exception] = ()) -> FakeBackend:
    """Create a fake backend. Callers are responsible for closing it.

    Returns:
        FakeBackend: The fake backend.
    """
    return FakeBackend(config, FactoringModel(config), responses)


@pytest.fixture
def config(tmp_path: Path) -> Config:
    """Build an isolated configuration without FactorDB credentials.

    Returns:
        Config: The test configuration.
    """
    return make_config(
        factordb_request_interval=0.0,
        mersenne_ca_request_interval=0.0,
        state_path=tmp_path,
        work_path=tmp_path / "work",
        yafu_path=tmp_path / "yafu",
    )


def rpc_response(*results: object) -> Mock:
    """Build an HTTP response carrying a batch of successful JSON-RPC results.

    Returns:
        Mock: The response mock.
    """
    body = [{"jsonrpc": "2.0", "id": i, "result": result} for i, result in enumerate(results)]
    return Mock(spec=requests.Response, json=Mock(return_value=body))


def rpc_error(code: int, message: str) -> Mock:
    """Build an HTTP response carrying a single JSON-RPC error.

    Returns:
        Mock: The response mock.
    """
    return Mock(spec=requests.Response, json=Mock(return_value=rpc_error_body(code, message)))


def rpc_error_body(code: int, message: str) -> list[dict[str, object]]:
    """Build the body of an HTTP response carrying a single JSON-RPC error.

    Returns:
        list[dict[str, object]]: The decoded body.
    """
    return [{"jsonrpc": "2.0", "id": 0, "error": {"code": code, "message": message}}]


def download(*numbers: int) -> Mock:
    """Build an HTTP response carrying the result of a download call.

    Returns:
        Mock: The response mock.
    """
    return rpc_response({"count": len(numbers), "numbers": [str(n) for n in numbers]})


def row(n: int, fid: int = 1) -> dict[str, object]:
    """Build a list_by_type row, truncating the preview as FactorDB does.

    Returns:
        dict[str, object]: The row.
    """
    decimal = str(n)
    return {"fid": fid, "digits": len(decimal), "preview": decimal[:100], "tail": decimal[100:][-100:], "term": ""}


def rpc_calls(http_request: Mock) -> list[tuple[str, dict[str, object]]]:
    """Collect the JSON-RPC calls made through a recording request mock.

    Returns:
        list[tuple[str, dict[str, object]]]: The method and parameters of each call, in order.
    """
    return [
        (cast("str", c["method"]), cast("dict[str, object]", c["params"]))
        for request in http_request.call_args_list
        for c in cast("list[dict[str, object]]", request.kwargs["json"])
    ]


def target_expr(params: Mapping[str, object]) -> str:
    """Get the expression of the number a JSON-RPC call targets.

    Returns:
        str: The target's expression.
    """
    target = cast("dict[str, object]", params["target"])
    return cast("str", target["expr"])


@pytest.fixture
def http_request(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Replace HTTP requests with a recording mock returning a composite.

    Returns:
        Mock: The recording request mock.
    """
    request = Mock(return_value=download(15))
    monkeypatch.setattr(HttpClient, "request", request)
    return request


@pytest.fixture
def factordb(config: Config) -> Iterator[FactorDB]:
    """Create a FactorDB backend and always stop its submission worker.

    Yields:
        FactorDB: The test backend.
    """
    backend = FactorDB(config, FactoringModel(config), state_database(config))
    try:
        yield backend
    finally:
        backend.close()


def test_trial_factoring_submits_to_generic_backend_once(config: Config) -> None:
    """Test that a completed number is submitted once to a generic backend."""
    submissions: list[tuple[Number, list[int], list[int]]] = []

    def record_submission(numbers: Collection[Number]) -> None:
        submissions.extend((number, number.prime_factors.copy(), number.composite_factors.copy()) for number in numbers)

    submit = Mock(side_effect=record_submission)
    backend = Mock(spec_set=Backend, submit=submit)
    number = Number(15, config, FactoringModel(config), backend)

    assert number.factor_stage(TF) is None

    assert number.factored
    assert submissions == [(number, [3, 5], [])]
    submit.assert_called_once_with([number])

    assert number.factor_stage(TF) is None

    assert submissions == [(number, [3, 5], [])]
    submit.assert_called_once_with([number])


def test_base_fetch_retries_failures_with_backoff(config: Config, wait: Mock) -> None:
    """Test that malformed responses and request errors are retried with exponential backoff."""
    backend = make_fake_backend(config, ["invalid", requests.RequestException("rejected"), "15\n"])

    try:
        numbers = backend.fetch(FetchCriteria(count=3, min_digits=2))
    finally:
        backend.close()

    assert {number.n for number in numbers} == {15}
    assert wait.call_args_list[:2] == [call(1.0), call(2.0)]


@pytest.mark.parametrize(
    ("fetch_limit", "count", "requested", "expected"),
    [
        (None, 1, 1, "Fetching 1 composite number from Fake\n"),
        (None, 3, 3, "Fetching 3 composite numbers from Fake\n"),
        (3, 3, 3, "Fetching 3 composite numbers from Fake\n"),
        (
            2,
            3,
            2,
            "Fetching 2 composite numbers from Fake, its maximum (3 requested)\n",
        ),
    ],
    ids=["single", "uncapped", "at-cap", "capped"],
)
def test_base_fetch_caps_the_count_and_logs_it_once(
    config: Config,
    wait: Mock,
    monkeypatch: pytest.MonkeyPatch,
    fetch_limit: int | None,
    count: int,
    requested: int,
    expected: str,
) -> None:
    """Test that a request is reduced to the most the service returns at once, logged once despite retries."""
    monkeypatch.setattr(FakeBackend, "_fetch_limit", Mock(return_value=fetch_limit))
    backend = make_fake_backend(config, [requests.RequestException("rejected"), "", "15\n"])
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", filter=lambda record: record["level"].name == "INFO")

    try:
        numbers = backend.fetch(FetchCriteria(count=count, min_digits=2))
    finally:
        logger.remove(sink)
        backend.close()

    assert {number.n for number in numbers} == {15}
    assert backend.requested == [requested] * 3
    assert [x for x in messages if x.startswith("Fetching")] == [expected]
    assert wait.call_args_list == [call(1.0), call(NO_WORK_DELAY)]


@pytest.mark.parametrize("blank_response", ["", "\n  \n"], ids=["empty", "whitespace"])
def test_base_fetch_retries_when_no_work_is_available(config: Config, wait: Mock, blank_response: str) -> None:
    """Test that a blank response is retried after a delay until composites are returned."""
    backend = make_fake_backend(config, [blank_response] * 5 + ["15\n"])

    try:
        numbers = backend.fetch(FetchCriteria(count=3, min_digits=2))
    finally:
        backend.close()

    assert {number.n for number in numbers} == {15}
    assert wait.call_args_list == [call(NO_WORK_DELAY)] * 5


def test_base_fetch_treats_all_excluded_by_max_digits_as_no_work(config: Config, wait: Mock) -> None:
    """Test that a response entirely above max_digits is retried like an empty one."""
    backend = make_fake_backend(config, ["1001\n"] * 5 + ["15\n"])

    try:
        assert backend.fetch(FetchCriteria(count=3, min_digits=2, max_digits=3)) == {
            Number(15, config, FactoringModel(config), backend)
        }
    finally:
        backend.close()

    assert wait.call_args_list == [call(NO_WORK_DELAY)] * 5


def test_base_fetch_discards_anything_that_is_not_composite(config: Config, wait: Mock) -> None:
    """Test that numbers with nothing to factor are dropped, and a response of only those is retried."""
    backend = make_fake_backend(config, ["1\n0\n-15\n7\n", "1\n15\n7\n21\n"])

    try:
        numbers = backend.fetch(FetchCriteria(count=4, min_digits=1))
    finally:
        backend.close()

    assert {number.n for number in numbers} == {15, 21}
    assert wait.call_args_list == [call(NO_WORK_DELAY)]


@pytest.mark.parametrize("response", ["", requests.RequestException("rejected")], ids=["no-work", "request-error"])
def test_base_fetch_abandons_the_wait_on_an_interrupt(config: Config, wait: Mock, response: str | Exception) -> None:
    """Test that an interrupt during a retry wait abandons the fetch instead of retrying."""
    wait.return_value = True
    backend = make_fake_backend(config, [response, "15\n"])

    try:
        assert backend.fetch(FetchCriteria(count=3, min_digits=2)) == set()
    finally:
        backend.close()

    assert wait.call_count == 1


def test_base_fetch_is_abandoned_when_the_request_is_interrupted(config: Config, wait: Mock) -> None:
    """Test that an interrupt during a fetch request abandons the fetch without retrying it."""
    backend = make_fake_backend(config, [Interrupted(), "15\n"])
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="WARNING")

    try:
        assert backend.fetch(FetchCriteria(count=3, min_digits=2)) == set()
    finally:
        logger.remove(sink)
        backend.close()

    assert backend.requested == [3]
    assert messages == ["Abandoning fetch from Fake due to an interrupt\n"]
    wait.assert_not_called()


def test_base_close_flushes_submissions(config: Config, sleep: Mock) -> None:
    """Test that closing submits every queued number with factors and counts the accepted factorizations."""
    backend = make_fake_backend(config)
    model = FactoringModel(config)
    factored = [Number(n, config, model, backend) for n in (15, 21)]
    unfactored = Number(35, config, model, backend)

    for number, factors in zip(factored, ([3, 5], [3, 7]), strict=True):
        number.prime_factors = factors

    backend.submit([*factored, unfactored])
    backend.close()

    assert backend.submitted == [15, 21]
    assert backend.get_successful_submission_count() == len(factored)
    sleep.assert_not_called()


def test_base_close_wakes_an_idle_submission_worker(config: Config) -> None:
    """Test that closing a backend with nothing queued doesn't wait out the idle worker's poll."""
    backend = make_fake_backend(config)
    # Long enough for the worker to be waiting on the empty queue, and short of its poll.
    time.sleep(POLL_INTERVAL / 5)
    start = time.monotonic()
    backend.close()

    assert time.monotonic() - start < POLL_INTERVAL / 2
    assert not backend._submit_thread.is_alive()


def test_base_submit_ignores_numbers_without_factors(config: Config) -> None:
    """Test that submitting only numbers with no factors found records and sends nothing."""
    backend = make_fake_backend(config)
    unfactored = Number(35, config, FactoringModel(config), backend)

    backend.submit([unfactored])
    backend.submit([])
    backend.close()

    assert backend.submitted == []
    assert backend.get_successful_submission_count() == 0
    assert pending(config) == []


def test_base_summarizes_each_batch_that_resolves_a_submission(config: Config, retry_wait: Mock) -> None:
    """Test that each batch with an accepted or rejected submission is summarized, but one that only failed is not."""
    backend = make_fake_backend(config)
    backend.outcomes[15] = [SubmitOutcome.FAILED, SubmitOutcome.ACCEPTED]
    backend.outcomes[21] = [SubmitOutcome.REJECTED]
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", filter=lambda record: record["level"].name == "INFO")

    try:
        backend.submit(make_factored(config, backend, [3, 5], [3, 7]))
        backend.close()
    finally:
        logger.remove(sink)

    # The worker may send 21 before or after the first attempt at 15.
    assert sorted(backend.submitted) == [15, 15, 21]
    assert sorted(messages) == [
        "Fake accepted 0 of 1 factorization\n",
        "Fake accepted 1 factorization\n",
        "Successfully submitted 1 factorization to Fake\n",
    ]
    assert retry_wait.called


def test_base_submit_records_the_factorization_as_it_stood(config: Config) -> None:
    """Test that a queued number is recorded with its factors and its assignment's expiry before it is sent."""
    recorded: list[list[Submission]] = []

    class RecordingBackend(FakeBackend):
        @override
        def _submit_number(self, submission: Submission) -> SubmitOutcome:
            recorded.append(SubmissionStore(state_database(config), config.backend).load())
            return super()._submit_number(submission)

    backend = RecordingBackend(config, FactoringModel(config), ())
    number = Number(15015, config, FactoringModel(config), backend)
    number.prime_factors = [3, 5]
    number.composite_factors = [1001]
    expires_at = time.time() + 600.0
    number.expires_at = expires_at

    backend.submit([number])
    backend.close()

    assert recorded == [[Submission(n=15015, prime_factors=(3, 5), composite_factors=(1001,), expires_at=expires_at)]]
    assert pending(config) == []


def test_base_submit_gives_unassigned_work_the_backends_lifetime(config: Config, retry_wait: Mock) -> None:
    """Test that a number without an assignment expires after the backend's submission lifetime."""
    backend = make_fake_backend(config)
    backend.outcomes[15] = [SubmitOutcome.FAILED] * SUBMIT_ATTEMPTS
    start = time.time()

    backend.submit(make_factored(config, backend, [3, 5]))
    backend.close()

    (submission,) = SubmissionStore(state_database(config), config.backend).load()
    assert submission.expires_at == pytest.approx(start + FakeBackend.submission_lifetime, abs=5.0)
    assert retry_wait.called


def test_base_retries_failed_submissions_then_leaves_them_for_the_next_run(
    config: Config, sleep: Mock, retry_wait: Mock
) -> None:
    """Test that a failed submission is retried with backoff, and kept once it runs out of attempts."""
    backend = make_fake_backend(config)
    backend.outcomes[15] = [SubmitOutcome.FAILED, SubmitOutcome.ACCEPTED]
    backend.outcomes[21] = [SubmitOutcome.FAILED] * (SUBMIT_ATTEMPTS + 1)
    backend.outcomes[35] = [SubmitOutcome.REJECTED]

    backend.submit(make_factored(config, backend, [3, 5], [3, 7], [5, 7]))
    backend.close()

    assert backend.submitted.count(15) == 2
    assert backend.submitted.count(21) == SUBMIT_ATTEMPTS
    assert backend.submitted.count(35) == 1
    assert backend.get_successful_submission_count() == 1
    assert retry_wait.call_args_list[0] == call(1.0)
    sleep.assert_not_called()
    assert pending(config) == [21]


def test_a_result_set_aside_is_retried_on_request(config: Config, sleep: Mock, retry_wait: Mock) -> None:
    """Test that a result set aside after failing repeatedly is sent again when asked, its attempts afresh."""
    backend = make_fake_backend(config)
    backend.outcomes[21] = [SubmitOutcome.FAILED] * (SUBMIT_ATTEMPTS + 1)

    backend.submit(make_factored(config, backend, [3, 7]))
    deadline = time.monotonic() + 10

    while time.monotonic() < deadline and not backend._set_aside:
        time.sleep(0.01)

    assert backend.submitted.count(21) == SUBMIT_ATTEMPTS
    assert backend.sending

    backend.retry_set_aside()
    backend.retry_set_aside()
    backend.close()

    # The first attempt after the retry fails too, and the next is accepted, as its attempts started afresh.
    assert backend.submitted.count(21) == SUBMIT_ATTEMPTS + 2
    assert backend.get_successful_submission_count() == 1
    assert retry_wait.called
    sleep.assert_not_called()
    assert pending(config) == []


def test_results_set_aside_are_left_stored_once_sending_has_stopped(config: Config) -> None:
    """Test that a retry after the worker gave up leaves the results set aside stored, for the next run."""
    backend = make_fake_backend(config)
    queued = QueuedSubmission(make_submission(3, 7))
    backend._set_aside = [queued]
    backend._give_up.set()

    try:
        assert not backend.sending
        backend.retry_set_aside()

        assert backend._set_aside == [queued]
    finally:
        backend.close()


def test_a_fetch_gives_up_at_the_time_given(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a fetch waiting for work ends at the time it is to give up by, rather than after its usual wait."""

    def sleeping(timeout: float, **_: object) -> bool:
        time.sleep(timeout)
        return False

    wait = Mock(side_effect=sleeping)
    monkeypatch.setattr(InterruptState, "wait", wait)
    backend = make_fake_backend(config, ["", "15\n"])
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="WARNING")
    start = time.monotonic()

    try:
        assert backend.fetch(FetchCriteria(count=3, min_digits=2, until=start + 0.3)) == set()
        assert backend.fetch(FetchCriteria(count=3, min_digits=2, until=time.monotonic() - 1.0)) == set()
    finally:
        logger.remove(sink)
        backend.close()

    assert time.monotonic() - start < NO_WORK_DELAY / 2
    assert backend.requested == [3]
    assert messages == ["Abandoning fetch from Fake, as the time limit was reached\n"] * 2


def test_a_fetch_held_to_its_assignments_asks_again_once_one_of_them_ends(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test that a service giving no work while assignments are held is asked again once one of them ends.

    The service may limit the assignments one holds, so the fetch says they are held, and rather than wait out
    NO_WORK_DELAY, asks again as soon as the result of one of them is accepted, freeing it.
    """

    def sleeping(timeout: float, **_: object) -> bool:
        time.sleep(timeout)
        return False

    monkeypatch.setattr(InterruptState, "wait", Mock(side_effect=sleeping))
    backend = make_assigning_backend(config, ["15\n", "", "21\n"])
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="INFO")

    try:
        (held,) = backend.fetch(FetchCriteria(count=1, min_digits=1))
        held.prime_factors = [3, 5]
        held.composite_factors = []
        timer = threading.Timer(0.2, backend.submit, [[held]])
        start = time.monotonic()
        timer.start()

        try:
            fetched = backend.fetch(FetchCriteria(count=1, min_digits=1))
        finally:
            timer.join()
    finally:
        logger.remove(sink)
        backend.close()

    assert {x.n for x in fetched} == {21}
    assert time.monotonic() - start < NO_WORK_DELAY / 2
    assert backend.submitted == [15]
    assert (
        "No work available from Fake between 1 and unlimited digits (1 assignment held). Retrying in 1m 05s or once an "
        "assignment ends...\n"
    ) in messages


@pytest.mark.parametrize(
    ("held", "assignments", "max_digits", "expected"),
    [
        (False, 0, None, "No work available from Fake between 60 and unlimited digits. Retrying in 1m 05s..."),
        (
            False,
            2,
            120,
            (
                "No work available from Fake between 60 and 120 digits (2 assignments held). Retrying in 1m 05s or "
                "once an assignment ends..."
            ),
        ),
        (
            True,
            2,
            None,
            (
                "Fake returned only composites in hand or awaiting submission. Retrying in 1m 05s or once an "
                "assignment ends..."
            ),
        ),
    ],
)
def test_waiting_for_work_says_why(
    config: Config,
    monkeypatch: pytest.MonkeyPatch,
    held: bool,
    assignments: int,
    max_digits: int | None,
    expected: str,
) -> None:
    """Test that waiting for work says the digits asked for, the assignments held, and when it asks again."""
    backend = make_assigning_backend(config)
    monkeypatch.setattr(backend, "_held_assignments", lambda: assignments)
    monkeypatch.setattr(backend, "_fetch_wait", Mock(return_value=False))
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="INFO")

    try:
        _ = backend._wait_for_work(FetchCriteria(count=1, min_digits=60, max_digits=max_digits), held=held)
    finally:
        logger.remove(sink)
        backend.close()

    assert messages == [f"{expected}\n"]


@pytest.mark.parametrize("outcome", [SubmitOutcome.ACCEPTED, SubmitOutcome.REJECTED, None], ids=str)
def test_an_assignment_ending_wakes_a_fetch_waiting_for_work(config: Config, outcome: SubmitOutcome | None) -> None:
    """Test that a result accepted, rejected or discarded as expired ends its assignment, waking a fetch waiting."""
    backend = make_assigning_backend(config)
    submission = Submission(n=15, prime_factors=(3, 5), composite_factors=(), expires_at=time.time() + 60.0)

    try:
        if outcome is None:
            backend._discard_expired([submission])
        else:
            backend.outcomes[15] = [outcome]
            _ = backend._submit_batch([QueuedSubmission(submission)])

        assert backend._freed.is_set()
    finally:
        backend.close()


def test_a_fetch_that_waits_for_work_says_so(config: Config, wait: Mock) -> None:
    """Test that a fetch sets the event its criteria give once it has waited for work, and not if it got some first."""
    backend = make_fake_backend(config, ["15\n", "", "21\n"])
    prompt, waited = threading.Event(), threading.Event()

    try:
        _ = backend.fetch(FetchCriteria(count=1, min_digits=1, waited=prompt))
        _ = backend.fetch(FetchCriteria(count=1, min_digits=1, waited=waited))
    finally:
        backend.close()

    assert not prompt.is_set()
    assert waited.is_set()
    assert wait.call_args_list == [call(NO_WORK_DELAY)]


@pytest.mark.usefixtures("wait")
def test_a_fetch_that_retries_after_a_failure_says_it_waited(config: Config) -> None:
    """Test that a fetch sets the event its criteria give once it has waited to ask again after a failed request."""
    backend = make_fake_backend(config, [requests.RequestException("rejected"), "15\n"])
    waited = threading.Event()

    try:
        assert {x.n for x in backend.fetch(FetchCriteria(count=1, min_digits=1, waited=waited))} == {15}
    finally:
        backend.close()

    assert waited.is_set()


def test_a_fetch_delayed_by_its_http_requests_says_it_waited(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a fetch whose request the HTTP client delayed past its spacing says it waited, unlike another thread.

    The HTTP client tells of a retry or rate limit (HttpClient's on_delay), as a submission's request in another thread
    may do while the fetch is underway, which leaves the fetch alone.
    """
    backend = make_fake_backend(config)
    waited = threading.Event()
    from_elsewhere: list[bool] = []

    # The client is the backend's own, telling it of delays.
    delayed = backend._http_client._on_delay
    assert delayed is not None

    def request(_criteria: FetchCriteria) -> list[int]:
        other = threading.Thread(target=delayed)
        other.start()
        other.join()
        from_elsewhere.append(waited.is_set())
        delayed()
        return [15]

    monkeypatch.setattr(backend, "_request_composites", request)

    try:
        _ = backend.fetch(FetchCriteria(count=1, min_digits=1, waited=waited))
    finally:
        backend.close()

    assert from_elsewhere == [False]
    assert waited.is_set()


def test_a_fetch_holding_no_assignments_waits_out_the_delay(config: Config, wait: Mock) -> None:
    """Test that a service that assigns work, giving none while no assignment is held, is asked again after a delay.

    It is asked sooner if one ends meanwhile, as the last held may have ended while it was asked.
    """
    backend = make_assigning_backend(config, ["", "15\n"])

    try:
        assert {x.n for x in backend.fetch(FetchCriteria(count=1, min_digits=1))} == {15}
    finally:
        backend.close()

    assert wait.call_args_list == [call(NO_WORK_DELAY, wake=backend._freed)]


@pytest.mark.usefixtures("wait")
def test_an_assignment_ended_before_a_fetch_asks_does_not_wake_its_wait(config: Config) -> None:
    """Test that a fetch forgets the assignments that ended before it asked, so that its wait isn't ended by them."""
    backend = make_assigning_backend(config, ["15\n"])
    backend._freed.set()

    try:
        _ = backend.fetch(FetchCriteria(count=1, min_digits=1))

        assert not backend._freed.is_set()
    finally:
        backend.close()


def test_a_fetch_takes_on_an_excluded_number_whose_assignment_ended_since(config: Config, wait: Mock) -> None:
    """Test that a number excluded as held is left out only while its assignment holds, and taken on afresh after.

    A continuous run's fetch may wait for work while a number it held as it began has its assignment expire, or is
    dropped, which the service then hands back.
    """
    backend = make_assigning_backend(config, ["15\n21\n33\n", "15\n21\n33\n35\n"])

    try:
        held = {x.n: x for x in backend.fetch(FetchCriteria(count=3, min_digits=2))}
        held[15].expires_at = 0.0
        backend.drop(held[21])

        numbers = backend.fetch(FetchCriteria(count=3, min_digits=2, exclude=frozenset(held)))

        assert {x.n for x in numbers} == {15, 21, 35}
        assert all(x is not held.get(x.n) for x in numbers)
        assert backend._held_assignments() == 4
    finally:
        backend.close()

    wait.assert_not_called()


def test_an_expired_assignment_isnt_counted_as_held(config: Config) -> None:
    """Test that an assignment that expired isn't counted as held, though kept until the service hands it back."""
    backend = make_assigning_backend(config, ["15\n21\n"])

    try:
        numbers = {x.n: x for x in backend.fetch(FetchCriteria(count=2, min_digits=2))}
        numbers[15].expires_at = 0.0

        assert backend._held_assignments() == 1
    finally:
        backend.close()


def test_a_result_awaiting_submission_counts_as_a_held_assignment(config: Config) -> None:
    """Test that a result not yet sent keeps its assignment held, as the service still counts it."""
    backend = make_assigning_backend(config)

    try:
        assert backend._held_assignments() == 0

        _ = backend._submissions.add([make_submission(3, 5)])

        assert backend._held_assignments() == 1
    finally:
        backend.close()


def test_a_wait_that_may_end_early_ends_after_its_delay_if_not(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a wait for work ended early once an assignment ends still ends after its delay if none does."""
    clock = [0.0]

    def sleeping(timeout: float, **_: object) -> bool:
        clock[0] += timeout
        return False

    monkeypatch.setattr(InterruptState, "wait", Mock(side_effect=sleeping))
    monkeypatch.setattr("factortool.backends.base.time", fake_time(monotonic=lambda: clock[0]))
    backend = make_assigning_backend(config)

    try:
        assert not backend._fetch_wait(NO_WORK_DELAY, wake=threading.Event())
    finally:
        backend.close()

    assert clock[0] == pytest.approx(NO_WORK_DELAY)


def test_a_fetch_is_given_up_once_its_run_fails(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a fetch waiting for work ends once the event its criteria give is set, as when its run fails."""
    stop = threading.Event()

    def stopping(_timeout: float, **_: object) -> bool:
        stop.set()
        return False

    wait = Mock(side_effect=stopping)
    monkeypatch.setattr(InterruptState, "wait", wait)
    backend = make_fake_backend(config, ["", "15\n"])
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="WARNING")

    try:
        assert backend.fetch(FetchCriteria(count=3, min_digits=2, stop=stop)) == set()
    finally:
        logger.remove(sink)
        backend.close()

    assert backend.requested == [3]
    assert messages == ["Abandoning fetch from Fake, as the run has failed\n"]


def test_a_fetch_leaves_out_the_numbers_excluded_or_whose_results_arent_sent(config: Config, wait: Mock) -> None:
    """Test that a fetch leaves out the numbers it is told to and those whose results are still to be sent."""
    backend = make_fake_backend(config, ["15\n21\n33\n35\n"])
    assert backend._submissions.add([make_submission(3, 7)])

    try:
        numbers = backend.fetch(FetchCriteria(count=4, min_digits=2, exclude=frozenset({33})))
    finally:
        backend.close()

    assert {x.n for x in numbers} == {15, 35}
    wait.assert_not_called()


def test_a_fetch_asks_past_the_numbers_left_out_and_keeps_the_smallest(config: Config, wait: Mock) -> None:
    """Test that a service that doesn't assign work is asked for as many more as are left out, the smallest kept.

    Otherwise a sequential fetch would get back the numbers a continuous run holds, and nothing else.
    """
    backend = make_fake_backend(config, ["15\n21\n33\n35\n39\n"])

    try:
        numbers = backend.fetch(FetchCriteria(count=2, min_digits=2, sequential=True, exclude=frozenset({15, 21})))
    finally:
        backend.close()

    assert backend.requested == [4]
    assert {x.n for x in numbers} == {33, 35}
    wait.assert_not_called()


def test_a_fetch_logs_the_numbers_it_keeps_not_those_it_asks_for(config: Config, wait: Mock) -> None:
    """Test that a fetch asking past the numbers left out logs the count it keeps and how many it will then hold.

    The larger request is logged only at debug level, as it would otherwise read as a fetch falling short.
    """
    backend = make_fake_backend(config, ["15\n21\n33\n35\n39\n"])
    messages: list[str] = []
    sink = logger.add(messages.append, format="{level} {message}", level="DEBUG")

    try:
        _ = backend.fetch(FetchCriteria(count=2, min_digits=2, sequential=True, exclude=frozenset({15, 21})))
    finally:
        logger.remove(sink)
        backend.close()

    assert [x for x in messages if "Fetch" in x or "Asking" in x] == [
        "INFO Fetching 2 composite numbers from Fake, to hold 4\n",
        "DEBUG Asking Fake for 4, to skip the 2 in hand or awaiting submission\n",
        "INFO Fetched 2 numbers from Fake\n",
    ]
    wait.assert_not_called()


def test_a_fetch_asks_past_the_numbers_left_out_only_up_to_the_maximum(
    config: Config, wait: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test that a request widened past the numbers left out is capped at the maximum, keeping the numbers wanted."""
    monkeypatch.setattr(FakeBackend, "_fetch_limit", Mock(return_value=3))
    backend = make_fake_backend(config, ["15\n21\n33\n"])
    messages: list[str] = []
    sink = logger.add(messages.append, format="{level} {message}", level="DEBUG")

    try:
        numbers = backend.fetch(FetchCriteria(count=2, min_digits=2, sequential=True, exclude=frozenset({15, 21})))
    finally:
        logger.remove(sink)
        backend.close()

    assert backend.requested == [3]
    assert {x.n for x in numbers} == {33}
    assert [x for x in messages if "Fetch" in x or "Asking" in x] == [
        "INFO Fetching 2 composite numbers from Fake, to hold 4\n",
        "DEBUG Asking Fake for 3, its maximum, to skip what it can of the 2 in hand or awaiting submission\n",
        "INFO Fetched 1 of the 2 numbers wanted from Fake\n",
    ]
    wait.assert_not_called()


def test_a_capped_fetch_says_how_many_it_will_hold(config: Config, wait: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a fetch capped at the maximum says so, and how many it will hold."""
    monkeypatch.setattr(FakeBackend, "_fetch_limit", Mock(return_value=2))
    backend = make_fake_backend(config, ["33\n35\n"])
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="INFO")

    try:
        _ = backend.fetch(FetchCriteria(count=3, min_digits=2, exclude=frozenset({15})))
    finally:
        logger.remove(sink)
        backend.close()

    assert backend.requested == [2]
    assert "Fetching 2 composite numbers from Fake, its maximum (3 requested), to hold 3\n" in messages
    wait.assert_not_called()


def test_a_fetch_falling_short_says_how_many_were_wanted(config: Config, wait: Mock) -> None:
    """Test that a fetch keeping fewer numbers than it wanted says how many it wanted."""
    backend = make_fake_backend(config, ["15\n17\n21\n"])
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="INFO")

    try:
        numbers = backend.fetch(FetchCriteria(count=4, min_digits=2))
    finally:
        logger.remove(sink)
        backend.close()

    assert {x.n for x in numbers} == {15, 21}
    assert "Fetched 2 of the 4 numbers wanted from Fake\n" in messages
    wait.assert_not_called()


@pytest.mark.usefixtures("wait")
def test_a_fetch_returning_only_numbers_left_out_says_so(config: Config) -> None:
    """Test that a fetch that got back only numbers left out says so, rather than that there was no work."""
    backend = make_fake_backend(config, ["15\n", "21\n"])
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="INFO")

    try:
        numbers = backend.fetch(FetchCriteria(count=1, min_digits=2, exclude=frozenset({15})))
    finally:
        logger.remove(sink)
        backend.close()

    assert {x.n for x in numbers} == {21}
    assert any(x.startswith("Fake returned only composites in hand or awaiting submission") for x in messages)
    assert not any(x.startswith("No work available") for x in messages)


def test_numbers_fetched_after_a_new_model_is_given_use_it(config: Config, wait: Mock) -> None:
    """Test that the numbers a backend fetches decide their steps with the model it was last given."""
    backend = make_fake_backend(config, ["15", "21"])
    refitted = FactoringModel(config)

    try:
        (before,) = backend.fetch(FetchCriteria(count=1, min_digits=2))
        backend.use_model(refitted)
        (after,) = backend.fetch(FetchCriteria(count=1, min_digits=2))
    finally:
        backend.close()

    assert before._model is not refitted
    assert after._model is refitted
    wait.assert_not_called()


def test_base_resubmits_what_a_previous_run_left_unsent(config: Config, sleep: Mock) -> None:
    """Test that submissions left in the database are sent when the next run starts, unless they have expired."""
    store = SubmissionStore(state_database(config), config.backend)
    assert store.add([make_submission(3, 5), make_submission(3, 7, lifetime=-1.0), make_submission(5, 7)])

    backend = make_fake_backend(config)
    backend.close()

    assert backend.submitted == [15, 35]
    assert backend.get_successful_submission_count() == 2
    assert pending(config) == []
    sleep.assert_not_called()


def test_base_discards_a_new_result_whose_assignment_has_expired(config: Config, retry_wait: Mock) -> None:
    """Test that a result from this run is never sent once its assignment has expired."""
    backend = make_fake_backend(config)
    (number,) = make_factored(config, backend, [3, 5])
    number.expires_at = time.time() - 1.0

    backend.submit([number])
    backend.close()

    assert backend.submitted == []
    assert backend.get_successful_submission_count() == 0
    retry_wait.assert_not_called()
    assert pending(config) == []


def test_base_discards_a_failed_result_whose_assignment_expired_before_a_retry(
    config: Config, monkeypatch: pytest.MonkeyPatch, retry_wait: Mock
) -> None:
    """Test that a failed submission is not attempted again once its assignment has expired during the attempt."""
    clock = [time.time()]
    monkeypatch.setattr("factortool.backends.base.time", fake_time(time=lambda: clock[0]))

    class ExpiringBackend(FakeBackend):
        @override
        def _submit_number(self, submission: Submission) -> SubmitOutcome:
            self.submitted.append(submission.n)
            clock[0] = submission.expires_at + 1.0
            return SubmitOutcome.FAILED

    backend = ExpiringBackend(config, FactoringModel(config), ())
    (number,) = make_factored(config, backend, [3, 5])
    number.expires_at = clock[0] + 600.0
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", level="WARNING")

    try:
        backend.submit([number])
        backend.close()
    finally:
        logger.remove(sink)

    assert backend.submitted == [15]
    assert messages == ["Discarding the result for 15 <2>, as it was not submitted in time\n"]
    retry_wait.assert_not_called()
    assert pending(config) == []


def test_base_leaves_a_failed_result_for_the_next_run_when_the_retry_wait_is_abandoned(
    config: Config, retry_wait: Mock
) -> None:
    """Test that the worker stops, keeping a failed submission, when its wait before another attempt is abandoned."""
    retry_wait.return_value = True
    backend = make_fake_backend(config)
    backend.outcomes[15] = [SubmitOutcome.FAILED, SubmitOutcome.ACCEPTED]

    backend.submit(make_factored(config, backend, [3, 5]))
    backend._submit_thread.join(timeout=5.0)
    assert not backend._submit_thread.is_alive()
    backend.close()

    assert backend.submitted == [15]
    assert backend.get_successful_submission_count() == 0
    retry_wait.assert_called_once_with(1.0)
    assert pending(config) == [15]


def test_base_stops_submitting_once_a_request_is_refused(config: Config, sleep: Mock, retry_wait: Mock) -> None:
    """Test that a refused request leaves it and everything after it unsent for the next run, without any retries."""
    backend = make_fake_backend(config)
    backend.outcomes[15] = [SubmitOutcome.DEFERRED]

    backend.submit(make_factored(config, backend, [3, 5], [3, 7]))
    backend._submit_thread.join(timeout=5.0)
    assert not backend._submit_thread.is_alive()
    backend.submit(make_factored(config, backend, [5, 7]))
    backend.close()

    assert backend.submitted == [15]
    assert backend.submissions_refused
    assert backend.get_successful_submission_count() == 0
    retry_wait.assert_not_called()
    assert pending(config) == [15, 21, 35]
    sleep.assert_not_called()


def test_base_refuses_to_fetch_once_a_submission_request_is_refused(config: Config, sleep: Mock) -> None:
    """Test that no work is fetched once the service has refused to accept the results of earlier work."""
    assert SubmissionStore(state_database(config), config.backend).add([make_submission(3, 5)])

    backend = RefusingBackend(config, FactoringModel(config), ["21\n"])
    backend._submit_thread.join(timeout=5.0)
    assert backend.submissions_refused

    try:
        with pytest.raises(PermanentHttpError, match="refused a submission request"):
            _ = backend.fetch(FetchCriteria(count=1, min_digits=1))
    finally:
        backend.close()

    assert backend.requested == []
    assert pending(config) == [15]
    sleep.assert_not_called()


def test_base_fetch_stops_retrying_once_a_submission_request_is_refused(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test that a refusal arriving while a fetch waits to try again abandons the fetch rather than retrying it."""
    monkeypatch.setattr("factortool.backends.base.RETRY_DELAY", 60.0)

    class OverlappingBackend(RefusingBackend):
        @override
        def _request_composites(self, criteria: FetchCriteria) -> list[int]:
            # The refusal arrives from the submission worker while the fetch waits before its next attempt.
            if not self.requested:
                self.submit(make_factored(config, self, [3, 5]))

            return super()._request_composites(criteria)

    backend = OverlappingBackend(config, FactoringModel(config), [requests.RequestException("503"), "21\n"])
    start = time.monotonic()

    try:
        with pytest.raises(PermanentHttpError, match="refused a submission request"):
            _ = backend.fetch(FetchCriteria(count=1, min_digits=1))
    finally:
        backend.close()

    assert time.monotonic() - start < 10.0
    assert backend.requested == [1]
    assert pending(config) == [15]


def test_base_keeps_the_assignments_fetched_as_a_submission_request_is_refused(config: Config) -> None:
    """Test that work returned by a fetch already sent when a submission request is refused is kept for the next run."""

    class InFlightBackend(AssigningBackend):
        @override
        def _request_composites(self, criteria: FetchCriteria) -> list[int]:
            self.submit(make_factored(config, self, [3, 5]))
            self._submit_thread.join(timeout=5.0)
            return super()._request_composites(criteria)

        @override
        def _submit_number(self, submission: Submission) -> SubmitOutcome:
            self.submitted.append(submission.n)
            return SubmitOutcome.DEFERRED

    backend = InFlightBackend(config, FactoringModel(config), ["21\n"])

    try:
        with pytest.raises(PermanentHttpError, match="refused a submission request"):
            _ = backend.fetch(FetchCriteria(count=1, min_digits=1))
    finally:
        backend.close()

    assert [x.n for x in retained(config)] == [21]
    assert pending(config) == [15]


def test_base_defers_the_rest_of_a_batch_after_a_refused_request(config: Config) -> None:
    """Test that the default batch submission sends nothing further once a request has been refused."""
    backend = make_fake_backend(config)
    backend.outcomes[21] = [SubmitOutcome.DEFERRED]

    try:
        outcomes = backend._submit_numbers([make_submission(3, 5), make_submission(3, 7), make_submission(5, 7)])
    finally:
        backend.close()

    assert outcomes == [SubmitOutcome.ACCEPTED, SubmitOutcome.DEFERRED, SubmitOutcome.DEFERRED]
    assert backend.submitted == [15, 21]


def test_base_honors_a_rate_limit_from_a_previous_run(config: Config) -> None:
    """Test that a rate limit recorded by a previous run holds back the next run's requests, however long it is."""
    rate_limited_until = time.time() + 6 * 3600.0
    SubmissionStore(state_database(config), config.backend).note_rate_limit(rate_limited_until)

    backend = make_fake_backend(config)

    try:
        assert backend._http_client.rate_limited_until == rate_limited_until
    finally:
        backend.close()


def test_base_close_gives_up_on_an_unresponsive_service(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that closing stops waiting once nothing has been resolved for FLUSH_TIMEOUT, keeping what is unsent."""
    monkeypatch.setattr("factortool.backends.base.FLUSH_TIMEOUT", 0.2)
    backend = UnreachableBackend(config, FactoringModel(config), ())
    backend.submit(make_factored(config, backend, [3, 5], [3, 7]))
    start = time.monotonic()

    backend.close()

    assert time.monotonic() - start < 5.0
    assert backend.submitted == [15]
    assert backend.get_successful_submission_count() == 0
    assert pending(config) == [15, 21]


def test_base_close_gives_up_at_once_on_an_interrupt(config: Config) -> None:
    """Test that an interrupt received while closing abandons the remaining submissions without losing them."""
    backend = UnreachableBackend(config, FactoringModel(config), ())
    backend.submit(make_factored(config, backend, [3, 5]))
    timer = threading.Timer(0.2, setattr, (backend._interrupts, "_level", 1))
    timer.start()
    start = time.monotonic()

    try:
        backend.close()
    finally:
        timer.cancel()

    assert time.monotonic() - start < 5.0
    assert pending(config) == [15]


def test_base_close_waits_out_a_rate_limit(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that time spent waiting for a rate limit to end does not count toward giving up."""
    monkeypatch.setattr("factortool.backends.base.FLUSH_TIMEOUT", 0.2)
    rate_limit = 1.0

    class RateLimitedBackend(FakeBackend):
        @override
        def _submit_number(self, submission: Submission) -> SubmitOutcome:
            if self._submission_wait(self._http_client.rate_limited_until - time.time()):
                raise Interrupted

            return super()._submit_number(submission)

    backend = RateLimitedBackend(config, FactoringModel(config), ())
    backend._http_client._rate_limited_until = time.time() + rate_limit
    backend.submit(make_factored(config, backend, [3, 5]))
    backend._closing_since = time.monotonic()
    backend._closing.set()
    start = time.monotonic()

    backend.close()

    assert time.monotonic() - start >= rate_limit * 0.9
    assert backend.submitted == [15]
    assert pending(config) == []


def test_base_close_does_not_wait_out_a_rate_limit_once_told_to_abandon(config: Config) -> None:
    """Test that a run ended by a termination signal or a third interrupt leaves rather than wait for a rate limit."""
    backend = UnreachableBackend(config, FactoringModel(config), ())
    backend._http_client._rate_limited_until = time.time() + 600.0
    backend._interrupts._level = ABORT
    backend.submit(make_factored(config, backend, [3, 5]))
    start = time.monotonic()

    backend.close()

    assert time.monotonic() - start < 5.0
    assert pending(config) == [15]


def test_base_wait_is_cut_short_when_closing_begins(config: Config) -> None:
    """Test that a backoff already under way ends when the backend starts closing, so the attempt is made at once."""
    backend = make_fake_backend(config)
    timer = threading.Timer(0.2, backend._closing.set)
    timer.start()
    start = time.monotonic()

    try:
        assert not backend._submission_wait(30.0)
    finally:
        timer.cancel()
        backend.close()

    assert time.monotonic() - start < 5.0


def test_base_close_survives_a_failed_worker(config: Config) -> None:
    """Test that a bug in a submission leaves the results in the database instead of hanging or losing them."""

    class BrokenBackend(FakeBackend):
        @override
        def _submit_number(self, submission: Submission) -> SubmitOutcome:
            msg = "bug"
            raise RuntimeError(msg)

    backend = BrokenBackend(config, FactoringModel(config), ())
    backend.submit(make_factored(config, backend, [3, 5]))
    backend.close()

    assert pending(config) == [15]


@pytest.mark.parametrize(
    ("n", "prime_factors", "composite_factors", "expected"),
    [
        (315, [3, 3, 5, 7], [], [3, 5]),
        (15015, [3, 5], [1001], [3, 5]),
        (9, [3, 3], [], [3]),
        (75, [3, 5, 5], [], [3, 5]),
    ],
    ids=["complete", "partial", "prime-power", "repeated-largest"],
)
def test_factordb_submits_distinct_factors_in_one_call(
    factordb: FactorDB,
    config: Config,
    http_request: Mock,
    sleep: Mock,
    n: int,
    prime_factors: list[int],
    composite_factors: list[int],
    expected: list[int],
) -> None:
    """Test that FactorDB receives each distinct prime factor, skipping the largest of a complete factorization."""
    http_request.return_value = rpc_response({"id": {"fid": 1, "kind": "stored"}, "status": "CF"})
    number = Number(n, config, FactoringModel(config), factordb)
    number.prime_factors = prime_factors
    number.composite_factors = composite_factors

    factordb.submit([number])
    factordb.close()

    assert factordb.get_successful_submission_count() == 1
    http_request.assert_called_once()
    assert rpc_calls(http_request) == [
        (
            "report_factors",
            {"target": {"expr": str(n)}, "factors": [str(f) for f in expected], "credit": False},
        )
    ]
    sleep.assert_not_called()


def test_factordb_skips_submission_of_a_prime(
    factordb: FactorDB, config: Config, http_request: Mock, sleep: Mock
) -> None:
    """Test that a number that turned out to be prime is not submitted."""
    number = Number(7, config, FactoringModel(config), factordb)

    factordb.submit([number])
    factordb.close()

    assert factordb.get_successful_submission_count() == 0
    http_request.assert_not_called()
    sleep.assert_not_called()


def test_factordb_counts_rejected_submission_as_failure(
    factordb: FactorDB, config: Config, http_request: Mock, sleep: Mock
) -> None:
    """Test that a factor rejected by FactorDB is logged and not counted or retried."""
    http_request.return_value = rpc_error(*REJECTED_FACTORS_ERROR)
    number = Number(15, config, FactoringModel(config), factordb)
    number.prime_factors = [3, 5]
    number.composite_factors = []

    factordb.submit([number])
    factordb.close()

    assert factordb.get_successful_submission_count() == 0
    http_request.assert_called_once()
    sleep.assert_not_called()


def test_factordb_leaves_repeated_submission_errors_for_the_next_run(
    factordb: FactorDB, config: Config, http_request: Mock, sleep: Mock, retry_wait: Mock
) -> None:
    """Test that a submission still failing after SUBMIT_ATTEMPTS attempts is kept, but not attempted again."""
    http_request.return_value = rpc_error(-32000, "database busy")
    number = Number(15, config, FactoringModel(config), factordb)
    number.prime_factors = [3, 5]
    number.composite_factors = []

    factordb.submit([number])
    factordb.close()

    assert factordb.get_successful_submission_count() == 0
    assert http_request.call_count == SUBMIT_ATTEMPTS
    assert retry_wait.call_args_list == [call(1.0), call(2.0), call(4.0), call(8.0)]
    sleep.assert_not_called()
    assert pending(config) == [15]


def test_factordb_retries_submission_errors(
    factordb: FactorDB, config: Config, http_request: Mock, sleep: Mock, retry_wait: Mock
) -> None:
    """Test that an error reported in a successful HTTP response is retried rather than discarding the submission."""
    http_request.side_effect = [
        rpc_error(-32603, "internal error"),
        Mock(spec=requests.Response, json=Mock(return_value=[])),
        rpc_response({"status": "FF"}),
    ]
    number = Number(15, config, FactoringModel(config), factordb)
    number.prime_factors = [3, 5]
    number.composite_factors = []

    factordb.submit([number])
    factordb.close()

    assert factordb.get_successful_submission_count() == 1
    assert http_request.call_count == 3
    assert retry_wait.call_args_list == [call(1.0), call(2.0)]
    sleep.assert_not_called()
    assert pending(config) == []


def test_factordb_does_not_retry_malformed_submissions(
    factordb: FactorDB, config: Config, http_request: Mock, sleep: Mock
) -> None:
    """Test that an error indicating a malformed request is not retried."""
    http_request.return_value = rpc_error(-32602, "invalid params")
    number = Number(15, config, FactoringModel(config), factordb)
    number.prime_factors = [3, 5]
    number.composite_factors = []

    factordb.submit([number])
    factordb.close()

    assert factordb.get_successful_submission_count() == 0
    http_request.assert_called_once()
    sleep.assert_not_called()


def make_factor_submission_responder(results_by_target: Mapping[str, object]) -> Callable[..., Mock]:
    """Create a callback for http_request.side_effect that simulates FactorDB submission responses.

    results_by_target maps each submitted number's expression (such as "15") to its report_factors result dictionary.
    The callback looks up each result by that expression, so submission order and batching do not affect the response.
    Other RPC calls receive a successful whoami result for the test user "x" to simulate being signed in.

    Returns:
        Callable[..., Mock]: A request callback returning a mock HTTP response containing the JSON-RPC results.
    """

    def respond(*_args: object, json: list[dict[str, object]], **_kwargs: object) -> Mock:
        results = [
            results_by_target[target_expr(cast("dict[str, object]", c["params"]))]
            if c["method"] == "report_factors"
            else {"found": True, "login": "x"}
            for c in json
        ]
        return rpc_response(*results)

    return respond


def submit_signed_in(config: Config, http_request: Mock, reports: Mapping[str, object]) -> list[str]:
    """Submit 15, 21 and 35 as a signed-in user, then close, with FactorDB answering each with the given report.

    Returns:
        list[str]: The messages logged while submitting and closing.
    """
    http_request.side_effect = make_factor_submission_responder(reports)
    backend = FactorDB(
        config.model_copy(update={"factordb_api_token": "secret"}),
        FactoringModel(config),
        state_database(config),
    )
    model = FactoringModel(config)
    numbers = [Number(n, config, model, backend) for n in (15, 21, 35)]

    for number, factors in zip(numbers, ([3, 5], [3, 7], [5, 7]), strict=True):
        number.prime_factors = factors
        number.composite_factors = []

    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}")

    try:
        backend.submit(numbers)
        backend.close()
    finally:
        logger.remove(sink)

    return messages


def test_factordb_reports_credited_factors(config: Config, http_request: Mock, sleep: Mock) -> None:
    """Test that credit is claimed for each submission and the credit FactorDB reports is totalled as a lower bound."""
    # The response for 21 claims no credit, as when a submission is repeated after its first response was lost.
    reports = {
        "15": {"status": "FF", "credited": 1},
        "21": {"status": "CF", "credited": 0},
        "35": {"status": "FF", "credited": 1},
    }

    messages = submit_signed_in(config, http_request, reports)

    assert [params["credit"] for method, params in rpc_calls(http_request) if method == "report_factors"] == [True] * 3
    assert "FactorDB accepted 3 factorizations, crediting 2 factors\n" in messages
    assert "FactorDB credited at least 2 factors to your account\n" in messages
    sleep.assert_not_called()


def make_submission(*prime_factors: int, lifetime: float = 3600.0) -> Submission:
    """Build the submission of a completely factored number from its prime factors.

    Returns:
        Submission: The submission, which expires after the given lifetime.
    """
    return Submission(
        n=math.prod(prime_factors),
        prime_factors=prime_factors,
        composite_factors=(),
        expires_at=time.time() + lifetime,
    )


def pending(config: Config) -> list[int]:
    """Read the composites whose submissions are still pending on disk.

    Returns:
        list[int]: The composites, in the order they were queued.
    """
    return [x.n for x in SubmissionStore(state_database(config), config.backend).load()]


def make_factored(config: Config, backend: BaseBackend, *factorizations: list[int]) -> list[Number]:
    """Build completely factored numbers from their prime factors.

    Returns:
        list[Number]: The factored numbers.
    """
    model = FactoringModel(config)
    numbers: list[Number] = []

    for factors in factorizations:
        number = Number(math.prod(factors), config, model, backend)
        number.prime_factors = factors
        number.composite_factors = []
        numbers.append(number)

    return numbers


def rpc_batch(*entries: object) -> Mock:
    """Build an HTTP response to a batch of JSON-RPC calls, where an RpcError entry stands for that call failing.

    Returns:
        Mock: The response mock.
    """
    body = [
        {"jsonrpc": "2.0", "id": i, "error": {"code": entry.code, "message": entry.message}}
        if isinstance(entry, RpcError)
        else {"jsonrpc": "2.0", "id": i, "result": entry}
        for i, entry in enumerate(entries)
    ]
    return Mock(spec=requests.Response, json=Mock(return_value=body))


def test_factordb_submits_a_single_number(factordb: FactorDB, http_request: Mock) -> None:
    """Test that a single submission is reported as a batch of one call."""
    http_request.return_value = rpc_batch({"status": "FF"})

    assert factordb._submit_number(make_submission(3, 5)) is SubmitOutcome.ACCEPTED

    assert rpc_calls(http_request) == [
        ("report_factors", {"target": {"expr": "15"}, "factors": ["3"], "credit": False}),
    ]


def test_factordb_does_not_report_a_number_as_its_own_factor(factordb: FactorDB, http_request: Mock) -> None:
    """Test that a malformed submission whose only factor to report is the number itself is not sent."""
    submission = Submission(n=7, prime_factors=(7, 7), composite_factors=(), expires_at=time.time() + 3600.0)

    assert factordb._submit_numbers([submission]) == [SubmitOutcome.REJECTED]

    http_request.assert_not_called()


def test_factordb_submits_a_batch_in_one_request(factordb: FactorDB, http_request: Mock) -> None:
    """Test that several numbers are reported in a single batch request, one report_factors call each."""
    http_request.return_value = rpc_batch({"status": "FF"}, {"status": "FF"}, {"status": "FF"})
    submissions = [make_submission(3, 5), make_submission(3, 7), make_submission(5, 7)]

    assert factordb._submit_numbers(submissions) == [SubmitOutcome.ACCEPTED] * len(submissions)

    http_request.assert_called_once()
    assert [target_expr(params) for _, params in rpc_calls(http_request)] == ["15", "21", "35"]


def test_factordb_reports_the_outcome_of_each_call_in_a_batch(factordb: FactorDB, http_request: Mock) -> None:
    """Test that only a failed call is left for another attempt, and a number with nothing to report is not sent."""
    http_request.return_value = rpc_batch(
        {"status": "FF"},
        RpcError(*REJECTED_FACTORS_ERROR),
        RpcError(-32000, "database busy"),
        RpcError(-32602, "invalid params"),
    )
    submissions = [
        make_submission(3, 5),
        make_submission(7),
        make_submission(3, 7),
        make_submission(5, 7),
        make_submission(7, 11),
    ]

    assert factordb._submit_numbers(submissions) == [
        SubmitOutcome.ACCEPTED,
        SubmitOutcome.REJECTED,
        SubmitOutcome.REJECTED,
        SubmitOutcome.FAILED,
        SubmitOutcome.REJECTED,
    ]

    http_request.assert_called_once()
    assert [target_expr(params) for _, params in rpc_calls(http_request)] == ["15", "21", "35", "77"]


@pytest.mark.parametrize(
    "error",
    [PermanentHttpError("HTTP 400"), rpc_error_body(-32600, "invalid request")[0] | {"id": None}],
    ids=["http", "rpc"],
)
def test_factordb_keeps_a_batch_that_is_refused_for_the_next_run(
    factordb: FactorDB, http_request: Mock, error: object
) -> None:
    """Test that a batch refused as a whole is not taken as a verdict on its factors, and is not sent again this run."""
    http_request.side_effect = [
        error if isinstance(error, Exception) else Mock(spec=requests.Response, json=Mock(return_value=error))
    ]
    submissions = [make_submission(3, 5), make_submission(7), make_submission(3, 7)]

    # The prime has nothing to report, so it was never part of the request.
    assert factordb._submit_numbers(submissions) == [
        SubmitOutcome.DEFERRED,
        SubmitOutcome.REJECTED,
        SubmitOutcome.DEFERRED,
    ]


def test_base_keeps_a_newer_result_when_an_older_one_is_resolved(config: Config, sleep: Mock) -> None:
    """Test that a carried-over result being accepted leaves a newer result for the same composite pending."""
    started = threading.Event()
    release = threading.Event()

    class SlowBackend(FakeBackend):
        @override
        def _submit_number(self, submission: Submission) -> SubmitOutcome:
            started.set()
            _ = release.wait(timeout=5.0)

            # Only the carried-over result gets an answer before the run ends.
            if len(self.submitted) > 0:
                raise Interrupted

            return super()._submit_number(submission)

    store = SubmissionStore(state_database(config), config.backend)
    assert store.add(
        [Submission(n=15015, prime_factors=(3, 5), composite_factors=(1001,), expires_at=time.time() + 600.0)]
    )

    backend = SlowBackend(config, FactoringModel(config), ())
    assert started.wait(timeout=5.0)
    backend.submit(make_factored(config, backend, [3, 5, 7, 11, 13]))
    release.set()
    backend.close()

    assert backend.get_successful_submission_count() == 1
    assert [x.prime_factors for x in store.load()] == [(3, 5, 7, 11, 13)]
    sleep.assert_not_called()


@pytest.mark.parametrize(
    "response",
    [Mock(spec=requests.Response, json=Mock(return_value=[])), requests.RequestException("unreachable")],
    ids=["malformed", "request-error"],
)
def test_factordb_leaves_a_whole_batch_for_another_attempt(
    factordb: FactorDB, http_request: Mock, response: object
) -> None:
    """Test that every call is left for another attempt when the batch as a whole fails."""
    http_request.side_effect = [response]
    submissions = [make_submission(3, 5), make_submission(3, 7)]

    assert factordb._submit_numbers(submissions) == [SubmitOutcome.FAILED] * len(submissions)


def test_base_worker_submits_a_backlog_in_batches(config: Config, sleep: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that numbers queued while a submission is in progress are submitted together, up to the batch size."""
    monkeypatch.setattr("factortool.backends.base.SUBMIT_MAX_HOLD", 0.0)
    started = threading.Event()
    release = threading.Event()
    batches: list[list[int]] = []

    class BatchingBackend(FakeBackend):
        submit_batch_size: ClassVar[int] = 2

        @override
        def _submit_numbers(self, submissions: Sequence[Submission]) -> list[SubmitOutcome]:
            started.set()
            _ = release.wait(timeout=5.0)
            batches.append([submission.n for submission in submissions])
            return [SubmitOutcome.ACCEPTED] * len(submissions)

    backend = BatchingBackend(config, FactoringModel(config), ())
    numbers = make_factored(config, backend, [3, 5], [3, 7], [5, 7], [7, 11])

    try:
        backend.submit(numbers[:1])
        assert started.wait(timeout=5.0)
        backend.submit(numbers[1:])
        release.set()
    finally:
        backend.close()

    assert batches == [[15], [21, 35], [77]]
    assert backend.get_successful_submission_count() == len(numbers)
    sleep.assert_not_called()


def test_factordb_counts_unaccepted_submission_as_failure(
    factordb: FactorDB, config: Config, http_request: Mock, sleep: Mock
) -> None:
    """Test that a number left with no known factors after reporting is not counted, as FactorDB returns no error."""
    http_request.return_value = rpc_response(
        {"created_ids": [], "id": {"kind": "literal", "text": "15"}, "status": "C"}
    )
    number = Number(15, config, FactoringModel(config), factordb)
    number.prime_factors = [3, 5]
    number.composite_factors = []

    factordb.submit([number])
    factordb.close()

    assert factordb.get_successful_submission_count() == 0
    http_request.assert_called_once()
    sleep.assert_not_called()


def test_fetch_downloads_the_smallest_composites(factordb: FactorDB, http_request: Mock) -> None:
    """Test that sequential fetch criteria map to a download call returning full decimals."""
    numbers = factordb.fetch(FetchCriteria(count=7, min_digits=2, sequential=True))

    assert {number.n for number in numbers} == {15}
    http_request.assert_called_once_with(
        "POST",
        API_URL,
        json=[
            {
                "jsonrpc": "2.0",
                "id": 0,
                "method": "download",
                "params": {"table": "C", "digits": 2, "count": 7, "decimal": True},
            }
        ],
        timeout=DOWNLOAD_TIMEOUT,
        wait=factordb._fetch_wait,
    )


def test_fetch_lists_composites_to_skip_some(factordb: FactorDB, http_request: Mock) -> None:
    """Test that a skip count is honored with list_by_type, which unlike download takes an offset."""
    http_request.return_value = rpc_response({"rows": [row(15)], "has_more": False})

    numbers = factordb.fetch(FetchCriteria(count=7, min_digits=2, max_digits=9, skip_count=11, sequential=True))

    assert {number.n for number in numbers} == {15}
    assert rpc_calls(http_request) == [
        ("list_by_type", {"table": "C", "min_digits": 2, "offset": 11, "limit": 7, "max_digits": 9})
    ]


@pytest.mark.parametrize(
    ("skip_count", "method", "limit_param", "limit"),
    [(0, "download", "count", MAX_DOWNLOAD_COUNT), (1, "list_by_type", "limit", MAX_LIST_COUNT)],
    ids=["download", "list"],
)
def test_fetch_caps_count(
    factordb: FactorDB, http_request: Mock, skip_count: int, method: str, limit_param: str, limit: int
) -> None:
    """Test that requests for more numbers than FactorDB returns at once are capped, by the call used."""
    if method == "list_by_type":
        http_request.return_value = rpc_response({"rows": [row(15)], "has_more": False})

    numbers = factordb.fetch(
        FetchCriteria(count=MAX_DOWNLOAD_COUNT + 1, min_digits=2, skip_count=skip_count, sequential=True)
    )

    assert {number.n for number in numbers} == {15}
    ((called, params),) = rpc_calls(http_request)
    assert called == method
    assert params[limit_param] == limit


def test_fetch_zero_skips_http_request(factordb: FactorDB, http_request: Mock) -> None:
    """Test that requesting zero numbers returns an empty set without HTTP."""
    assert factordb.fetch(FetchCriteria(count=0, min_digits=2)) == set()
    http_request.assert_not_called()


def download_call(digits: int, count: int, *, random_last: bool = False) -> tuple[str, dict[str, object]]:
    """Build the download call for up to count composites with at least the given digit count, smallest first.

    Returns:
        tuple[str, dict[str, object]]: The method and parameters of the call.
    """
    params: dict[str, object] = {"table": "C", "digits": digits, "count": count, "decimal": True}

    if random_last:
        params["random_last"] = True

    return ("download", params)


def test_fetch_samples_the_last_digit_count_by_default(factordb: FactorDB, http_request: Mock) -> None:
    """Test that by default one download takes the smallest composites but samples the largest size it reaches."""
    http_request.return_value = download(15, 21, 10001)

    numbers = factordb.fetch(FetchCriteria(count=7, min_digits=2))

    assert {number.n for number in numbers} == {15, 21, 10001}
    assert rpc_calls(http_request) == [download_call(2, 7, random_last=True)]


def test_fetch_of_one_skips_the_range_check(factordb: FactorDB, http_request: Mock) -> None:
    """Test that fetching one composite with a maximum digit count sends the download alone, as it is the check."""
    http_request.return_value = download(15)

    numbers = factordb.fetch(FetchCriteria(count=1, min_digits=2, max_digits=3))

    assert {number.n for number in numbers} == {15}
    assert rpc_calls(http_request) == [download_call(2, 1, random_last=True)]


@pytest.mark.parametrize("sequential", [True, False], ids=["sequential", "random"])
@pytest.mark.parametrize(
    ("returned", "expected"),
    [
        ([15, 999, 1001], {15, 999}),
        ([999], {999}),
    ],
    ids=["mixed", "inclusive-bound"],
)
def test_fetch_filters_max_digits(
    factordb: FactorDB, http_request: Mock, returned: list[int], expected: set[int], *, sequential: bool
) -> None:
    """Test that max_digits, which download does not take, is enforced locally, once one is in range."""
    # A finite side effect makes an unexpected retry fail instead of hanging.
    http_request.side_effect = [download(returned[0]), download(*returned)]

    numbers = factordb.fetch(FetchCriteria(count=3, min_digits=2, max_digits=3, sequential=sequential))

    assert {number.n for number in numbers} == expected
    assert rpc_calls(http_request) == [download_call(2, 1), download_call(2, 3, random_last=not sequential)]


@pytest.mark.parametrize("sequential", [True, False], ids=["sequential", "random"])
@pytest.mark.parametrize("returned", [[], [1001]], ids=["none", "too-large"])
def test_fetch_checks_for_a_composite_in_range_first(
    factordb: FactorDB, http_request: Mock, wait: Mock, returned: list[int], *, sequential: bool
) -> None:
    """Test that a range without composites costs one small request, not a batch of composites that are too large."""
    http_request.side_effect = [download(*returned), download(15), download(15)]

    numbers = factordb.fetch(FetchCriteria(count=3, min_digits=2, max_digits=3, sequential=sequential))

    assert {number.n for number in numbers} == {15}
    assert rpc_calls(http_request) == [
        download_call(2, 1),
        download_call(2, 1),
        download_call(2, 3, random_last=not sequential),
    ]
    assert wait.call_args_list == [call(NO_WORK_DELAY)]


@pytest.mark.parametrize("decimal", ["+15", " 15", "1_5", "15.0", "", "\u0661\u0665"])
def test_fetch_skips_a_download_that_is_not_decimal(factordb: FactorDB, http_request: Mock, decimal: str) -> None:
    """Test that a downloaded number that is not plainly decimal is skipped, keeping the rest."""
    http_request.return_value = rpc_response({"count": 2, "numbers": [decimal, "21"]})

    assert factordb._request_composites(FetchCriteria(count=2, min_digits=2, sequential=True)) == [21]


def test_fetch_skips_a_download_too_long_to_convert(
    factordb: FactorDB, http_request: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test that a decimal longer than Python converts to an integer is skipped, keeping the rest."""
    monkeypatch.setattr(sys, "get_int_max_str_digits", Mock(return_value=640))
    http_request.return_value = download(21, 10**640 + 1)

    assert factordb._request_composites(FetchCriteria(count=2, min_digits=2, sequential=True)) == [21]


def test_fetch_requests_decimals_for_truncated_previews(factordb: FactorDB, http_request: Mock) -> None:
    """Test that numbers whose preview is truncated are expanded with a batch of get_number calls."""
    large = [10**150 + 7, 10**200 + 9]
    http_request.side_effect = [
        rpc_response({"rows": [row(15, 1), row(large[0], 2), row(large[1], 3)], "has_more": True}),
        rpc_response({"decimal": str(large[0])}, {"decimal": str(large[1])}),
    ]

    numbers = factordb._request_composites(FetchCriteria(count=3, min_digits=2, skip_count=1, sequential=True))

    assert numbers == [15, *large]
    assert rpc_calls(http_request)[1:] == [
        ("get_number", {"target": {"id": 2}, "decimal": True}),
        ("get_number", {"target": {"id": 3}, "decimal": True}),
    ]


def test_fetch_skips_numbers_without_decimals(factordb: FactorDB, http_request: Mock) -> None:
    """Test that a number whose decimal expansion FactorDB omits is skipped."""
    http_request.side_effect = [
        rpc_response({"rows": [row(15, 1), row(10**150 + 7, 2)], "has_more": False}),
        rpc_response({"decimal_omitted": True}),
    ]

    assert factordb._request_composites(FetchCriteria(count=2, min_digits=2, skip_count=1, sequential=True)) == [15]


def test_fetch_skips_decimals_of_the_wrong_length(factordb: FactorDB, http_request: Mock) -> None:
    """Test that a number whose decimal expansion disagrees with its reported digit count is skipped."""
    http_request.side_effect = [
        rpc_response({"rows": [row(15, 1), row(10**150 + 7, 2)], "has_more": False}),
        rpc_response({"decimal": "123"}),
    ]

    assert factordb._request_composites(FetchCriteria(count=2, min_digits=2, skip_count=1, sequential=True)) == [15]


def test_parse_rpc_responses_orders_results_by_id() -> None:
    """Test that batch results are matched to their calls by id rather than position."""
    body = [{"jsonrpc": "2.0", "id": 1, "result": "b"}, {"jsonrpc": "2.0", "id": 0, "result": "a"}]

    assert parse_rpc_responses(body, 2) == ["a", "b"]


@pytest.mark.parametrize(
    "body",
    [
        {"jsonrpc": "2.0", "id": 0, "result": 1},
        [],
        ["result"],
        [{"jsonrpc": "2.0", "id": 1, "result": 1}],
        [{"jsonrpc": "2.0", "id": 0}],
        [{"jsonrpc": "2.0", "id": None, "result": 1}],
    ],
    ids=["not-a-batch", "wrong-length", "not-an-object", "missing-id", "no-result", "null-id"],
)
def test_parse_rpc_responses_rejects_malformed_responses(body: object) -> None:
    """Test that malformed batch responses raise a ValueError."""
    with pytest.raises(ValueError):  # ruff: ignore[pytest-raises-too-broad] (Pydantic and our own messages differ)
        _ = parse_rpc_responses(body, 1)


@pytest.mark.parametrize("code", [-32700, -32600, -32601, -32602])
def test_parse_rpc_responses_treats_invalid_requests_as_permanent(code: int) -> None:
    """Test that errors indicating an invalid request are not retried."""
    with pytest.raises(PermanentHttpError, match="unsupported"):
        _ = parse_rpc_responses(rpc_error_body(code, "unsupported"), 1)


@pytest.mark.parametrize("batch", [False, True], ids=["single", "batch"])
def test_parse_rpc_responses_raises_errors_without_an_id(*, batch: bool) -> None:
    """Test that an error not tied to any call, as for an unparseable batch, is raised with its own message."""
    response: dict[str, object] = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}

    with pytest.raises(PermanentHttpError, match="Parse error"):
        _ = parse_rpc_responses([response] if batch else response, 2)


def test_parse_rpc_responses_raises_other_errors() -> None:
    """Test that other errors are raised as ordinary request exceptions."""
    with pytest.raises(RpcError, match="Division by zero") as exc_info:
        _ = parse_rpc_responses(rpc_error_body(-32000, "eval: Division by zero"), 1)

    assert not isinstance(exc_info.value, PermanentHttpError)


def test_factordb_verifies_api_token(config: Config, http_request: Mock) -> None:
    """Test that a configured token is verified, sent with requests and used to claim credit."""
    http_request.return_value = rpc_response({"found": True, "login": "FactorFinder"})
    backend = FactorDB(
        config.model_copy(update={"factordb_api_token": "secret"}),
        FactoringModel(config),
        state_database(config),
    )

    try:
        headers = backend._http_client.session.headers
        assert rpc_calls(http_request) == [("whoami", {"session": "secret"})]
        assert headers["X-Fdb-User-Token"] == "secret"
        assert headers["User-Agent"] == build_user_agent()
        assert backend._signed_in
    finally:
        backend.close()


def test_factordb_rejects_unrecognized_api_token(config: Config, http_request: Mock) -> None:
    """Test that an unrecognized token is a permanent error rather than a silent fallback to anonymous submission."""
    http_request.return_value = rpc_response({"found": False})

    with pytest.raises(PermanentHttpError, match="does not recognize"):
        _ = FactorDB(
            config.model_copy(update={"factordb_api_token": "bogus"}),
            FactoringModel(config),
            state_database(config),
        )


@pytest.mark.parametrize(
    "response",
    [
        requests.RequestException("unreachable"),
        rpc_response({"login": "FactorFinder"}),
        rpc_error(-32000, "database busy"),
    ],
    ids=["request-error", "malformed", "rpc-error"],
)
def test_factordb_retries_until_the_token_is_verified(
    config: Config, http_request: Mock, wait: Mock, response: object
) -> None:
    """Test that a token FactorDB can't verify for now is tried again with backoff, as a fetch would be."""
    http_request.side_effect = [response, response, rpc_response({"found": True, "login": "FactorFinder"})]
    backend = FactorDB(
        config.model_copy(update={"factordb_api_token": "secret"}),
        FactoringModel(config),
        state_database(config),
    )

    try:
        assert backend._signed_in
    finally:
        backend.close()

    assert wait.call_args_list == [call(1.0), call(2.0)]


def test_factordb_stops_verifying_the_token_on_an_interrupt(config: Config, http_request: Mock, wait: Mock) -> None:
    """Test that an interrupt while waiting to verify the token ends startup, rather than submitting without credit."""
    wait.return_value = True
    http_request.side_effect = [requests.RequestException("unreachable")]

    with pytest.raises(Interrupted):
        _ = FactorDB(
            config.model_copy(update={"factordb_api_token": "secret"}),
            FactoringModel(config),
            state_database(config),
        )

    http_request.assert_called_once()


def test_factordb_without_token_is_anonymous(factordb: FactorDB, http_request: Mock) -> None:
    """Test that no token means no verification request and no token header."""
    http_request.assert_not_called()
    assert "X-Fdb-User-Token" not in factordb._http_client.session.headers
    assert not factordb._signed_in


def test_factordb_retries_method_not_allowed(factordb: FactorDB, monkeypatch: pytest.MonkeyPatch, wait: Mock) -> None:
    """Test that FactorDB's occasional 405 Method Not Allowed is retried as a transient failure."""
    not_allowed = requests.Response()
    not_allowed.status_code = HTTPStatus.METHOD_NOT_ALLOWED
    ok = download(15)
    ok.status_code = HTTPStatus.OK
    monkeypatch.setattr(factordb._http_client.session, "request", Mock(side_effect=[not_allowed, ok]))

    assert [x.n for x in factordb.fetch(FetchCriteria(count=1, min_digits=2))] == [15]
    assert wait.call_args_list == [call(1.0)]


@pytest.mark.parametrize(
    ("count", "min_digits", "max_digits", "skip_count", "message"),
    [
        (-1, 1, None, 0, "count must be nonnegative"),
        (1, 1, None, -1, "skip_count must be nonnegative"),
        (1, 0, None, 0, "min_digits must be at least 1"),
        (1, -1, None, 0, "min_digits must be at least 1"),
        (1, 3, 2, 0, "max_digits must be at least min_digits"),
        (1, 1, None, 1, "skip_count requires sequential"),
    ],
)
def test_fetch_criteria_rejects_invalid_constraints(
    count: int, min_digits: int, max_digits: int | None, skip_count: int, message: str
) -> None:
    """Test invalid constraints are rejected at construction."""
    with pytest.raises(ValueError, match=message):
        _ = FetchCriteria(count=count, min_digits=min_digits, max_digits=max_digits, skip_count=skip_count)


def test_fetch_criteria_accepts_boundary_values() -> None:
    """Test zero counts and equal positive digit bounds are valid."""
    criteria = FetchCriteria(count=0, min_digits=1, max_digits=1, skip_count=0)

    assert criteria.count == 0
    assert criteria.min_digits == criteria.max_digits == 1
    assert criteria.skip_count == 0


@pytest.mark.parametrize("status_code", [400, 403, 404])
def test_base_fetch_does_not_retry_permanent_errors(config: Config, sleep: Mock, status_code: int) -> None:
    """Test that a permanent client error escapes the fetch loop instead of being retried."""
    backend = make_fake_backend(config, [PermanentHttpError(f"HTTP {status_code}"), "15\n"])

    try:
        with pytest.raises(PermanentHttpError):
            _ = backend.fetch(FetchCriteria(count=3, min_digits=2))
    finally:
        backend.close()

    sleep.assert_not_called()


def test_factordb_stops_if_token_verification_is_invalid(config: Config, http_request: Mock) -> None:
    """Test that a permanent error while verifying the token is raised rather than ignored."""
    http_request.return_value = rpc_error(-32602, "invalid params")

    with pytest.raises(PermanentHttpError, match="invalid params"):
        _ = FactorDB(
            config.model_copy(update={"factordb_api_token": "secret"}),
            FactoringModel(config),
            state_database(config),
        )


class RecordingBatchesBackend(FakeBackend):
    """A fake backend that records each batch it is asked to submit."""

    submit_batch_size: ClassVar[int] = 3

    def __init__(self, config: Config) -> None:
        """Initialize the backend with no batches submitted."""
        self.batches: list[list[int]] = []
        self.batch_sent: threading.Event = threading.Event()
        super().__init__(config, FactoringModel(config), ())

    @override
    def _submit_numbers(self, submissions: Sequence[Submission]) -> list[SubmitOutcome]:
        self.batches.append([submission.n for submission in submissions])
        self.batch_sent.set()
        return [SubmitOutcome.ACCEPTED] * len(submissions)


def test_base_holds_a_partial_batch_until_it_is_full(config: Config) -> None:
    """Test that results arriving close together are held until they fill a batch, which is then sent at once."""
    backend = RecordingBatchesBackend(config)
    numbers = make_factored(config, backend, [3, 5], [3, 7], [5, 7], [7, 11])

    try:
        backend.submit(numbers[:1])
        assert not backend.batch_sent.wait(timeout=0.5)
        backend.submit(numbers[1:])
        assert backend.batch_sent.wait(timeout=5.0)
        assert backend.batches == [[15, 21, 35]]
    finally:
        backend.close()

    assert backend.batches == [[15, 21, 35], [77]]


def test_base_sends_a_partial_batch_once_its_hold_ends(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that a partial batch is sent without waiting to close once its oldest result has been held long enough."""
    monkeypatch.setattr("factortool.backends.base.SUBMIT_MAX_HOLD", 0.5)
    backend = RecordingBatchesBackend(config)

    try:
        start = time.monotonic()
        backend.submit(make_factored(config, backend, [3, 5]))
        assert backend.batch_sent.wait(timeout=5.0)
        assert time.monotonic() - start >= 0.5
    finally:
        backend.close()

    assert backend.batches == [[15]]


def test_base_sends_an_isolated_result_at_once(config: Config) -> None:
    """Test that a result arriving long after the previous one is sent without waiting for others to join it."""
    backend = RecordingBatchesBackend(config)
    backend._last_queued = time.monotonic() - 60.0

    try:
        backend.submit(make_factored(config, backend, [3, 5]))
        assert backend.batch_sent.wait(timeout=5.0)
    finally:
        backend.close()

    assert backend.batches == [[15]]


def test_base_does_not_hold_a_result_close_to_expiry(config: Config) -> None:
    """Test that a result whose assignment expires within the hold is sent at once rather than risk expiring."""
    backend = RecordingBatchesBackend(config)
    (number,) = make_factored(config, backend, [3, 5])
    number.expires_at = time.time() + 20.0

    try:
        backend.submit([number])
        assert backend.batch_sent.wait(timeout=5.0)
    finally:
        backend.close()

    assert backend.batches == [[15]]


def test_base_close_sends_a_held_batch_at_once(config: Config) -> None:
    """Test that closing sends a held partial batch without waiting for its hold to end."""
    backend = RecordingBatchesBackend(config)
    backend.submit(make_factored(config, backend, [3, 5], [3, 7]))

    start = time.monotonic()
    backend.close()

    assert time.monotonic() - start < 5.0
    assert backend.batches == [[15, 21]]


def test_base_sends_what_a_previous_run_left_unsent_without_holding_it(config: Config) -> None:
    """Test that results carried over from a previous run are sent at once, even as a partial batch."""
    assert SubmissionStore(state_database(config), config.backend).add([make_submission(3, 5)])
    backend = RecordingBatchesBackend(config)

    try:
        assert backend.batch_sent.wait(timeout=5.0)
    finally:
        backend.close()

    assert backend.batches == [[15]]


def test_base_close_does_not_count_request_spacing_as_a_stall(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that waiting out the request interval while closing doesn't give up on a service that is answering."""
    monkeypatch.setattr("factortool.backends.base.FLUSH_TIMEOUT", 0.3)
    response = requests.Response()
    response.status_code = 200

    class SpacedBackend(FakeBackend):
        @override
        def _submit_number(self, submission: Submission) -> SubmitOutcome:
            _ = self._http_client.request("POST", "https://example.invalid/", timeout=1.0, wait=self._submission_wait)
            return super()._submit_number(submission)

    backend = SpacedBackend(config, FactoringModel(config), ())
    monkeypatch.setattr(backend._http_client.session, "request", Mock(return_value=response))

    # FakeBackend spaces its requests a second apart, well beyond the shortened flush timeout.
    backend.submit(make_factored(config, backend, [3, 5], [3, 7]))
    backend.close()

    assert backend.submitted == [15, 21]
    assert pending(config) == []


class AssigningBackend(FakeBackend):
    """A fake backend whose service reserves the composites it hands out."""

    assigns_work: bool = True
    assignment_lifetime: float = 3600.0


# The stages of the pretests.
TF, RHO, PM1 = 0, 1, 2

# Products of two primes too large for trial factoring to find.
HARD_COMPOSITES = (1000003 * 1000033, 1000037 * 1000039)


def make_assigning_backend(config: Config, responses: Iterable[str | Exception] = ()) -> AssigningBackend:
    """Create a fake backend that assigns work. Callers are responsible for closing it.

    Returns:
        AssigningBackend: The fake backend.
    """
    return AssigningBackend(config, FactoringModel(config), responses)


def retained(config: Config) -> list[Assignment]:
    """Read the stored assignments as they stand, without discarding any that have expired.

    Returns:
        list[Assignment]: The assignments, smallest composite first.
    """
    with state_database(config).transaction() as db:
        return read_assignments(db, config.backend)


def retain(config: Config, *assignments: Assignment) -> None:
    """Leave assignments stored, as a previous run would have."""
    store = AssignmentStore(state_database(config), config.backend)
    store.record(assignments)


def test_assigned_work_is_recorded_as_soon_as_it_is_fetched(config: Config) -> None:
    """Test that fetched composites are recorded with their expiry before any work is done on them."""
    backend = make_assigning_backend(config, ["15\n21\n"])
    start = time.time()

    try:
        numbers = backend.fetch(FetchCriteria(count=2, min_digits=1))

        assert {x.n for x in numbers} == {15, 21}
        assert [(x.n, x.factors) for x in retained(config)] == [(15, (15,)), (21, (21,))]
        assert all(x.expires_at == pytest.approx(start + backend.assignment_lifetime, abs=5.0) for x in numbers)
        assert all(x.expires_at == y.expires_at for x, y in zip(sorted(numbers), retained(config), strict=True))
    finally:
        backend.close()


def test_work_that_is_not_assigned_is_not_recorded(config: Config) -> None:
    """Test that a backend that does not assign work leaves no assignment state, and resumes nothing."""
    backend = make_fake_backend(config, ["15\n"])

    try:
        (number,) = backend.fetch(FetchCriteria(count=1, min_digits=1))
        assert number.factor_stage(TF) is None

        assert number.expires_at is None
        assert backend.resume() == set()
    finally:
        backend.close()

    assert retained(config) == []


def test_progress_on_an_assigned_number_is_recorded_as_it_is_made(config: Config) -> None:
    """Test that factors found for an assigned number are recorded at once, before the run ends."""
    backend = make_assigning_backend(config, [f"{2 * HARD_COMPOSITES[0]}\n"])

    try:
        (number,) = backend.fetch(FetchCriteria(count=1, min_digits=1))
        assert number.factor_stage(TF) is None

        assert [x.factors for x in retained(config)] == [(2, HARD_COMPOSITES[0])]
    finally:
        backend.close()


def test_a_finished_number_is_released_once_its_result_is_stored(
    monkeypatch: pytest.MonkeyPatch, config: Config
) -> None:
    """Test that a factored number leaves the assignment state only after its result has been stored."""
    backend = make_assigning_backend(config, ["15\n21\n"])
    pending_at_release: list[list[int]] = []
    release = AssignmentStore.release

    def recording_release(store: AssignmentStore, composites: Iterable[int]) -> None:
        pending_at_release.append(pending(config))
        release(store, composites)

    monkeypatch.setattr(AssignmentStore, "release", recording_release)

    try:
        numbers = sorted(backend.fetch(FetchCriteria(count=2, min_digits=1)))
        assert numbers[0].factor_stage(TF) is None

        assert [x.n for x in retained(config)] == [21]
    finally:
        backend.close()

    assert pending_at_release == [[15]]
    assert backend.submitted == [15]


def test_a_composite_assigned_again_keeps_its_progress_and_takes_the_new_expiry(config: Config) -> None:
    """Test that a held composite handed out again is returned as the same number, with the later expiry."""
    n = 2 * HARD_COMPOSITES[0]
    retain(config, Assignment(n=n, expires_at=time.time() + 60.0, factors=(2, HARD_COMPOSITES[0])))
    backend = make_assigning_backend(config, [f"{n}\n"])
    start = time.time()

    try:
        (resumed,) = backend.resume()
        (fetched,) = backend.fetch(FetchCriteria(count=1, min_digits=1))

        assert fetched is resumed
        assert fetched.prime_factors == [2]
        assert fetched.expires_at == pytest.approx(start + backend.assignment_lifetime, abs=5.0)
        assert [(x.factors, x.expires_at) for x in retained(config)] == [((2, HARD_COMPOSITES[0]), fetched.expires_at)]
    finally:
        backend.close()


def test_resumed_work_continues_from_the_factors_already_found(config: Config) -> None:
    """Test that a retained number is rebuilt with its factors and its original expiry."""
    expires_at = time.time() + 1800.0
    retain(config, Assignment(n=15015, expires_at=expires_at, factors=(3, 5, 1001)))
    backend = make_assigning_backend(config)

    try:
        (number,) = backend.resume()

        assert (number.prime_factors, number.composite_factors) == ([3, 5], [1001])
        assert number.expires_at == expires_at
    finally:
        backend.close()


def test_resumed_work_continues_from_the_methods_already_run(monkeypatch: pytest.MonkeyPatch, config: Config) -> None:
    """Test that a retained number skips the work saved for its composites, and saves the work done since at once."""
    composite = HARD_COMPOSITES[0]
    saved = CompositeProgress(n=composite, completed=frozenset({"tf", "rho"}))
    retain(
        config, Assignment(n=2 * composite, expires_at=time.time() + 1800.0, factors=(2, composite), progress=(saved,))
    )
    backend = make_assigning_backend(config)
    calls: list[str] = []

    def factor_yafu(n: int, method: str, *_args: object) -> list[int]:
        calls.append(method)
        return [n]

    monkeypatch.setattr("factortool.number.factor_yafu", factor_yafu, raising=True)

    try:
        (number,) = backend.resume()
        assert number.progress == (saved,)

        assert number.factor_stage(TF) is None
        assert number.factor_stage(RHO) is None
        assert retained(config)[0].progress == (saved,)

        assert number.factor_stage(PM1) is None
        assert calls == ["pm1"]
        assert retained(config)[0].progress == (saved.after("pm1"),)
    finally:
        backend.close()


def test_resumed_work_continues_ecm_from_the_level_reached(monkeypatch: pytest.MonkeyPatch, config: Config) -> None:
    """Test that the engine resumes ECM on a retained number after its saved level, saving each level as it ends."""
    composite = HARD_COMPOSITES[0]
    level = ECM_MIN_LEVEL + 1
    saved = CompositeProgress(n=composite, completed=frozenset({"tf", "rho", "pm1"}), ecm_work=schedule_work(level))
    retain(config, Assignment(n=composite, expires_at=time.time() + 1800.0, progress=(saved,)))
    backend = make_assigning_backend(config)
    levels: list[int] = []
    retained_levels: list[int] = []

    def factor_ecm(n: int, level: int, *_args: object, curves: int) -> EcmRun:
        retained_levels.append(retained(config)[0].progress[0].ecm_level)
        levels.append(level)
        return EcmRun([n], EcmWork(b1=ECM_CURVES[level][1], curves=curves))

    monkeypatch.setattr("factortool.number.factor_ecm", factor_ecm, raising=True)
    backend._model = ecm_to(level + 2)
    monkeypatch.setattr("factortool.number.Number.factor_final", Mock(return_value=None), raising=True)

    try:
        (number,) = backend.resume()
        assert not number.started

        assert FactorEngine(config, InterruptState()).run([number]) == EngineStatus.SUCCESS
        assert levels == [level + 1, level + 2]
        assert retained_levels == [level, level + 1]
        assert retained(config)[0].progress == (saved.model_copy(update={"ecm_work": schedule_work(level + 2)}),)
    finally:
        backend.close()


def test_a_resumed_number_skipped_entirely_is_not_started(config: Config) -> None:
    """Test that a retained number whose saved work covers a method is not counted as started by it."""
    saved = CompositeProgress(n=HARD_COMPOSITES[0], completed=frozenset({"tf"}))
    retain(config, Assignment(n=HARD_COMPOSITES[0], expires_at=time.time() + 1800.0, progress=(saved,)))
    backend = make_assigning_backend(config)

    try:
        (number,) = backend.resume()
        assert number.factor_stage(TF) is None

        assert number.outcome == Outcome.NOT_STARTED
    finally:
        backend.close()


def test_resumed_work_ignores_progress_for_factors_it_does_not_have(config: Config) -> None:
    """Test that saved progress is dropped for a composite that is not among the factors, or if they are unusable."""
    expires_at = time.time() + 1800.0
    stray = (
        CompositeProgress(n=1003, ecm_work=schedule_work(5)),
        CompositeProgress(n=15015, ecm_work=schedule_work(5)),
    )
    kept = CompositeProgress(n=1001, completed=frozenset({"tf"}))
    retain(
        config,
        Assignment(n=15015, expires_at=expires_at, factors=(3, 5, 1001), progress=(*stray, kept)),
        Assignment(n=15015 * 17, expires_at=expires_at, factors=(3, 5, 7), progress=stray),
    )
    backend = make_assigning_backend(config)

    try:
        assert {x.n: x.progress for x in backend.resume()} == {15015: (kept,), 15015 * 17: ()}
    finally:
        backend.close()


def test_resumed_work_with_inconsistent_factors_is_recorded_as_rebuilt(config: Config) -> None:
    """Test that factors rejected when a retained number is rebuilt are dropped from the state as well."""
    retain(config, Assignment(n=15015, expires_at=time.time() + 1800.0, factors=(3, 5, 7)))
    backend = make_assigning_backend(config)

    try:
        _ = backend.resume()

        assert [x.factors for x in retained(config)] == [(15015,)]
    finally:
        backend.close()


def test_work_whose_result_is_awaiting_resubmission_is_not_resumed(config: Config) -> None:
    """Test that a run killed between storing a result and releasing its assignment doesn't factor it again."""
    expires_at = time.time() + 1800.0
    retain(config, Assignment(n=15, expires_at=expires_at), Assignment(n=21, expires_at=expires_at))
    assert SubmissionStore(state_database(config), config.backend).add([make_submission(3, 5)])
    backend = make_assigning_backend(config)

    try:
        assert [x.n for x in backend.resume()] == [21]
        assert [x.n for x in retained(config)] == [21]
    finally:
        backend.close()

    assert backend.submitted == [15]


def test_closing_retains_unfinished_work_and_drops_what_has_expired(config: Config) -> None:
    """Test that the state left for the next run holds only the unfinished assignments that are still held."""
    backend = make_assigning_backend(config, ["15\n21\n"])

    try:
        held, expiring = sorted(backend.fetch(FetchCriteria(count=2, min_digits=1)))
        expiring.expires_at = time.time() - 1.0
        backend.checkpoint(expiring)
    finally:
        backend.close()

    assert [x.n for x in retained(config)] == [held.n]


def test_a_dropped_assignment_is_not_retained_or_recorded_again(config: Config) -> None:
    """Test that a number given up isn't left for the next run, even if its progress is checkpointed afterwards."""
    backend = make_assigning_backend(config, ["15\n21\n"])

    try:
        dropped, kept = sorted(backend.fetch(FetchCriteria(count=2, min_digits=1)))
        dropped.drop_assignment()
        backend.checkpoint(dropped)
        dropped.drop_assignment()
    finally:
        backend.close()

    assert [x.n for x in retained(config)] == [kept.n]


def test_dropping_a_number_of_a_backend_that_assigns_nothing_does_nothing(config: Config) -> None:
    """Test that a backend that keeps no assignments has none to drop."""
    backend = make_fake_backend(config)

    try:
        Number(15, config, FactoringModel(config), backend).drop_assignment()
    finally:
        backend.close()


def test_progress_is_not_recorded_for_a_number_the_backend_does_not_hold(config: Config) -> None:
    """Test that a number that was never assigned, or has been released, is not added back to the state."""
    backend = make_assigning_backend(config)
    number = Number(15, config, FactoringModel(config), backend)
    number.expires_at = time.time() + 600.0

    try:
        backend.checkpoint(number)
    finally:
        backend.close()

    assert retained(config) == []


def test_progress_is_not_recorded_for_a_number_without_an_assignment(config: Config) -> None:
    """Test that a number with no assignment expiry is not recorded, even by a backend that assigns work."""
    backend = make_assigning_backend(config)
    number = Number(15, config, FactoringModel(config), backend)

    try:
        backend.checkpoint(number)
    finally:
        backend.close()

    assert retained(config) == []


def test_closing_reports_a_failure_to_retain_unfinished_work(monkeypatch: pytest.MonkeyPatch, config: Config) -> None:
    """Test that losing track of unfinished assignments is raised by close, after the submissions are stored."""
    backend = make_assigning_backend(config)
    compact = Mock()
    monkeypatch.setattr(backend._submissions, "close", compact)
    monkeypatch.setattr(AssignmentStore, "close", Mock(side_effect=OSError("disk full")))

    with pytest.raises(OSError, match="disk full"):
        backend.close()

    compact.assert_called_once_with()


def test_factors_found_before_a_method_is_abandoned_are_recorded(
    monkeypatch: pytest.MonkeyPatch, config: Config
) -> None:
    """Test that an abort partway through a method still records the factors it had already found."""
    n = math.prod(HARD_COMPOSITES)
    retain(config, Assignment(n=n, expires_at=time.time() + 1800.0, factors=HARD_COMPOSITES))
    backend = make_assigning_backend(config)
    factor_yafu = Mock(side_effect=[[1000003, 1000033], Interrupted()])
    monkeypatch.setattr("factortool.number.factor_yafu", factor_yafu, raising=True)

    try:
        (number,) = backend.resume()

        with pytest.raises(Interrupted):
            _ = number.factor_stage(RHO)

        assert [sorted(x.factors) for x in retained(config)] == [[1000003, 1000033, HARD_COMPOSITES[1]]]
    finally:
        backend.close()


class UnreachableAssigningBackend(UnreachableBackend):
    """A fake backend that assigns work and whose service never answers a submission."""

    assigns_work: bool = True
    assignment_lifetime: float = 3600.0


def close_abandoning_submissions(backend: BaseBackend) -> None:
    """Close a backend, interrupting it shortly after it starts flushing its submissions."""
    timer = threading.Timer(0.2, setattr, (backend._interrupts, "_level", 1))
    timer.start()

    try:
        backend.close()
    finally:
        timer.cancel()


def break_submission_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every attempt to store a submission fail, as if the disk were full, until the test undoes it."""
    monkeypatch.setattr(
        "factortool.submissions.insert_submission", Mock(side_effect=DatabaseError("disk full")), raising=True
    )


def test_a_result_that_fails_to_be_stored_keeps_its_assignment(monkeypatch: pytest.MonkeyPatch, config: Config) -> None:
    """Test that a result that never reaches the database is kept with its assignment, and submitted when resumed."""
    break_submission_storage(monkeypatch)
    backend = UnreachableAssigningBackend(config, FactoringModel(config), ["15\n"])

    try:
        (number,) = backend.fetch(FetchCriteria(count=1, min_digits=1))
        assert number.factor_stage(TF) is None

        assert [(x.n, x.factors) for x in retained(config)] == [(15, (3, 5))]
    finally:
        with pytest.raises(DatabaseError, match="disk full"):
            close_abandoning_submissions(backend)

    assert [(x.n, x.factors) for x in retained(config)] == [(15, (3, 5))]

    monkeypatch.undo()
    resuming = make_assigning_backend(config)

    try:
        assert resuming.resume() == set()
    finally:
        resuming.close()

    assert resuming.submitted == [15]
    assert retained(config) == []


def test_a_result_that_fails_to_be_stored_is_released_once_submitted(
    monkeypatch: pytest.MonkeyPatch, config: Config
) -> None:
    """Test that the assignment retained for an unstored result is released once the result is resolved."""
    break_submission_storage(monkeypatch)
    backend = make_assigning_backend(config, ["15\n"])

    try:
        (number,) = backend.fetch(FetchCriteria(count=1, min_digits=1))
        assert number.factor_stage(TF) is None
    finally:
        backend.close()

    assert backend.submitted == [15]
    assert retained(config) == []


def test_a_result_that_fails_to_be_stored_is_released_once_stored_at_close(
    monkeypatch: pytest.MonkeyPatch, config: Config
) -> None:
    """Test that the assignment retained for an unstored result is released once closing stores the result."""
    break_submission_storage(monkeypatch)
    backend = UnreachableAssigningBackend(config, FactoringModel(config), ["15\n"])

    try:
        (number,) = backend.fetch(FetchCriteria(count=1, min_digits=1))
        assert number.factor_stage(TF) is None
        monkeypatch.undo()
    finally:
        close_abandoning_submissions(backend)

    assert pending(config) == [15]
    assert retained(config) == []


def test_closing_before_resuming_keeps_the_saved_assignments(config: Config) -> None:
    """Test that a run that ends before resuming its saved work leaves that work for the next run."""
    expires_at = time.time() + 1800.0
    retain(config, Assignment(n=15015, expires_at=expires_at, factors=(3, 5, 1001)))

    backend = make_assigning_backend(config)
    backend.close()

    assert [(x.n, x.factors) for x in retained(config)] == [(15015, (3, 5, 1001))]


def test_progress_is_recorded_before_the_next_cofactor_is_factored(
    monkeypatch: pytest.MonkeyPatch, config: Config
) -> None:
    """Test that a split is recorded before the method moves on to the next composite factor."""
    n = math.prod(HARD_COMPOSITES)
    retain(config, Assignment(n=n, expires_at=time.time() + 1800.0, factors=HARD_COMPOSITES))
    backend = make_assigning_backend(config)
    seen: list[list[int]] = []

    def factor(composite: int, *_args: object) -> list[int]:
        seen.append(sorted(x for assignment in retained(config) for x in assignment.factors))
        return [1000003, 1000033] if composite == HARD_COMPOSITES[0] else [composite]

    monkeypatch.setattr("factortool.number.factor_yafu", factor, raising=True)

    try:
        (number,) = backend.resume()
        assert number.factor_stage(RHO) is None
    finally:
        backend.close()

    assert seen == [sorted(HARD_COMPOSITES), [1000003, 1000033, HARD_COMPOSITES[1]]]


def test_progress_is_recorded_before_a_composite_factor_is_factored_further(
    monkeypatch: pytest.MonkeyPatch, config: Config
) -> None:
    """Test that a final method's split is recorded before its composite factors are factored in turn."""
    n = math.prod(HARD_COMPOSITES)
    retain(config, Assignment(n=n, expires_at=time.time() + 1800.0))
    backend = make_assigning_backend(config)
    seen: list[list[int]] = []

    splits: dict[int, list[int]] = {
        n: list(HARD_COMPOSITES),
        HARD_COMPOSITES[0]: [1000003, 1000033],
        HARD_COMPOSITES[1]: [1000037, 1000039],
    }

    def run_final(_number: Number, composite: int, _method: str, **_kwargs: object) -> list[int]:
        seen.append(sorted(x for assignment in retained(config) for x in assignment.factors))
        return splits[composite]

    monkeypatch.setattr(Number, "_run_final", run_final)

    backend._model = FinishingModel({"siqs": 1.0})

    try:
        (number,) = backend.resume()
        number.factor_final()
    finally:
        backend.close()

    assert seen == [[n], sorted(HARD_COMPOSITES), [1000003, 1000033, HARD_COMPOSITES[1]]]
    assert backend.submitted == [n]


@pytest.mark.parametrize(("backend_name", "backend_class"), [("factordb", FactorDB), ("mersenne_ca", MersenneCA)])
def test_create_backend_builds_the_configured_backend(
    config: Config, backend_name: BackendName, backend_class: type[BaseBackend]
) -> None:
    """Test that the factory builds the backend the configuration names, giving it the run log."""
    config = make_config(**(config.model_dump() | {"backend": backend_name, "gimps_login": "tester"}))
    database = state_database(config)
    runs = RunLog(database, start_session(database, SessionInfo(backend=backend_name, factoring_mode="standard")))
    backend = create_backend(config, FactoringModel(config), database, InterruptState(), runs)

    try:
        assert type(backend) is backend_class
        assert isinstance(backend, BaseBackend)
        assert backend._runs is runs
    finally:
        backend.close()


def test_fetched_and_resumed_numbers_record_their_runs(config: Config) -> None:
    """Test that the numbers a backend hands out, whether fetched or resumed, record their runs in its run log."""
    database = state_database(config)
    runs = RunLog(database, start_session(database, SessionInfo(backend="factordb", factoring_mode="standard")))
    retain(config, Assignment(n=21, expires_at=time.time() + 1800.0))
    backend = make_assigning_backend(config, ["15\n"])
    backend._runs = runs

    try:
        numbers = backend.resume() | backend.fetch(FetchCriteria(count=1, min_digits=1))

        for number in numbers:
            assert number.factor_stage(TF) is None
    finally:
        backend.close()

    with database.transaction() as db:
        recorded = db.execute("SELECT method, n, outcome FROM runs WHERE session_id IS NOT NULL ORDER BY n").fetchall()

    assert recorded == [("tf", "15", "split"), ("tf", "21", "split")]
