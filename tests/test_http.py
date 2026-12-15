# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 Jason Lynch <jason@aexoden.com>
"""Tests for the shared HTTP client."""

from __future__ import annotations

import datetime as dt
import sys
import threading
import time

from typing import TYPE_CHECKING, TypedDict, Unpack
from unittest.mock import Mock

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence

import pytest
import requests

from loguru import logger

from factortool.__about__ import PROJECT_URL, __version__
from factortool.http import (
    DEFAULT_RATE_LIMIT_DELAY,
    MIN_RATE_LIMIT_DELAY,
    HttpClient,
    PermanentHttpError,
    build_user_agent,
    get_too_many_requests_delay,
    parse_http_date,
)
from factortool.interrupt import Interrupted

from .helpers import fake_time

URL = "https://example.com/"


@pytest.mark.parametrize(
    ("identity", "encoded"),
    [
        ("FactorFinder", "FactorFinder"),
        ("用户", "%E7%94%A8%E6%88%B7"),
        ("Renée", "Ren%C3%A9e"),
        ("name(test)", "name%28test%29"),
        ("name\r\nvalue", "name%0D%0Avalue"),
    ],
)
def test_user_agent_encodes_account_names(identity: str, encoded: str) -> None:
    """Test that the User-Agent encodes account names correctly."""
    assert build_user_agent(identity) == (f"factortool/{__version__} ({encoded}; +{PROJECT_URL})")


def test_user_agent_identifies_the_tool_and_project() -> None:
    """Test that the User-Agent names the tool, its version and the project URL."""
    assert build_user_agent() == f"factortool/{__version__} (+{PROJECT_URL})"


def test_user_agent_includes_the_configured_account() -> None:
    """Test that the User-Agent includes the configured account name."""
    assert build_user_agent("FactorFinder") == f"factortool/{__version__} (FactorFinder; +{PROJECT_URL})"


def test_user_agent_override_wins() -> None:
    """Test that a configured override replaces the composed User-Agent."""
    assert build_user_agent("FactorFinder", "custom/1.0") == "custom/1.0"


def test_client_sends_the_user_agent() -> None:
    """Test that the client sends the given User-Agent."""
    client = HttpClient("test", 1.0, "factortool/test")

    assert client.session.headers["User-Agent"] == "factortool/test"


def test_client_defaults_to_the_composed_user_agent() -> None:
    """Test that the client defaults to the composed User-Agent."""
    assert HttpClient("test", 1.0).session.headers["User-Agent"] == build_user_agent()


def make_response(status_code: int, headers: dict[str, str] | None = None) -> requests.Response:
    """Build a bare response with the given status code and headers.

    Returns:
        requests.Response: The constructed HTTP response.
    """
    response = requests.Response()
    response.status_code = status_code
    response.headers.update(headers or {})
    return response


# The time at which the clock used by make_client starts.
START_TIME = 1_000_000.0


class ClientOptions(TypedDict, total=False):
    """Options a test may pass on to the HTTP client."""

    rate_limited_until: float
    on_rate_limit: Callable[[float], None]
    transient_status_codes: Collection[int]
    on_delay: Callable[[], None]


def make_client(
    monkeypatch: pytest.MonkeyPatch,
    outcomes: Sequence[requests.Response | requests.RequestException],
    **options: Unpack[ClientOptions],
) -> tuple[HttpClient, list[float]]:
    """Build a client whose requests yield the given outcomes in order, on a clock of its own.

    The clock starts at START_TIME and advances only by the sleeps recorded, as the waits sleeping builds record them.

    Returns:
        tuple[HttpClient, list[float]]: The constructed HTTP client and the sleeps its clock advances by.
    """
    client = HttpClient("Test", 1.0, **options)
    remaining = iter(outcomes)
    sleeps: list[float] = []

    def fake_request(*_args: object, **_kwargs: object) -> requests.Response:
        outcome = next(remaining)

        if isinstance(outcome, requests.RequestException):
            raise outcome

        return outcome

    monkeypatch.setattr(client.session, "request", fake_request)
    monkeypatch.setattr(
        "factortool.http.time",
        fake_time(time=lambda: START_TIME + sum(sleeps), monotonic=lambda: sum(sleeps)),
    )

    return client, sleeps


def sleeping(sleeps: list[float]) -> Callable[[float], bool]:
    """Build a wait that records its sleeps on a client's clock, as a backend's wait does without an interrupt.

    Args:
        sleeps: The sleeps make_client returned with the client, which its clock advances by.

    Returns:
        Callable[[float], bool]: The wait, which never abandons the request.
    """

    def wait(delay: float) -> bool:
        sleeps.append(delay)
        return False

    return wait


def get(client: HttpClient, wait: Callable[[float], bool]) -> requests.Response:
    """Make a GET request, waiting between attempts with the given wait.

    Returns:
        requests.Response: The response.
    """
    return client.request("GET", URL, timeout=3.0, wait=wait)


def giving_up_after(sleeps: list[float], waits: int) -> Callable[[float], bool]:
    """Build a wait that sleeps as sleeping does, abandoning the request when it is called for the given time.

    Args:
        sleeps: The sleeps make_client returned with the client.
        waits: The call to the wait, counting those for a rate limit, that abandons the request.

    Returns:
        Callable[[float], bool]: The wait.
    """
    sleep = sleeping(sleeps)
    calls = 0

    def wait(delay: float) -> bool:
        nonlocal calls
        calls += 1
        return calls >= waits or sleep(delay)

    return wait


@pytest.mark.parametrize(
    "failure",
    [
        lambda: make_response(429, {"Retry-After": "10"}),
        lambda: make_response(503),
        lambda: make_response(500),
        lambda: make_response(408),
        lambda: requests.Timeout("timed out"),
        lambda: requests.ConnectionError("refused"),
    ],
    ids=["429", "503", "500", "408", "timeout", "connection"],
)
def test_every_failure_is_retried_until_the_wait_gives_up(
    monkeypatch: pytest.MonkeyPatch, failure: Callable[[], requests.Response | requests.RequestException]
) -> None:
    """Tests that each kind of failure is retried, waiting before each attempt, until the wait abandons the request."""
    waits = 3
    client, sleeps = make_client(monkeypatch, [failure() for _ in range(waits + 1)])

    with pytest.raises(Interrupted):
        _ = get(client, giving_up_after(sleeps, waits))

    assert len(sleeps) == waits - 1


def test_every_attempt_is_logged_with_its_duration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests that each attempt is logged at DEBUG with how long it took, whether or not a response arrived."""
    client, sleeps = make_client(monkeypatch, [])
    attempts: list[requests.Response | requests.RequestException] = [
        requests.Timeout("timed out"),
        requests.ConnectionError("refused"),
        make_response(200),
    ]
    outcomes = iter(attempts)

    def slow_request(*_args: object, **_kwargs: object) -> requests.Response:
        sleeps.append(2.5)
        outcome = next(outcomes)

        if isinstance(outcome, requests.RequestException):
            raise outcome

        return outcome

    monkeypatch.setattr(client.session, "request", slow_request)
    messages: list[str] = []
    sink = logger.add(messages.append, format="{message}", filter=lambda record: record["level"].name == "DEBUG")

    try:
        _ = get(client, sleeping(sleeps))
    finally:
        logger.remove(sink)

    assert messages == [
        "GET https://example.com/ timed out after 2.50s\n",
        "GET https://example.com/ failed after 2.50s: ConnectionError\n",
        "GET https://example.com/ returned HTTP 200 after 2.50s\n",
    ]


@pytest.mark.parametrize("status_code", [400, 403, 404, 405, 422])
def test_permanent_client_errors_are_not_retried(monkeypatch: pytest.MonkeyPatch, status_code: int) -> None:
    """Tests that a permanent client error fails on the first attempt without sleeping."""
    client, sleeps = make_client(monkeypatch, [make_response(status_code), make_response(200)])

    with pytest.raises(PermanentHttpError, match=f"Unexpected HTTP {status_code}.*Not retrying"):
        _ = get(client, sleeping(sleeps))

    assert sleeps == []


def test_service_specific_transient_status_codes_are_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests that a status code the service reports as transient is retried with backoff, as a 503 would be."""
    ok = make_response(200)
    client, sleeps = make_client(
        monkeypatch, [make_response(405), make_response(405), ok], transient_status_codes={405}
    )

    assert get(client, sleeping(sleeps)) is ok
    assert sleeps == [1.0, 2.0]


def test_failures_are_retried_until_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests that failures are retried for as long as the wait allows, returning the eventual success."""
    failures = 10
    ok = make_response(200)
    client, sleeps = make_client(monkeypatch, [make_response(503)] * failures + [ok])

    assert get(client, sleeping(sleeps)) is ok
    assert len(sleeps) == failures


def test_rate_limit_does_not_advance_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests that the server-dictated 429 wait is honored and leaves the backoff timer unchanged."""
    client, sleeps = make_client(
        monkeypatch,
        [make_response(503), make_response(429, {"Retry-After": "7"}), make_response(503), make_response(200)],
    )

    _ = get(client, sleeping(sleeps))

    assert sleeps == [1.0, 7.0, 2.0]


@pytest.mark.parametrize(
    ("retry_after", "delay"),
    [
        (None, DEFAULT_RATE_LIMIT_DELAY),
        ("", DEFAULT_RATE_LIMIT_DELAY),
        ("soon", DEFAULT_RATE_LIMIT_DELAY),
        ("90", 90.0),
        ("0", MIN_RATE_LIMIT_DELAY),
        ("-5", MIN_RATE_LIMIT_DELAY),
        ("Thu, 01 Jan 1970 00:00:00 GMT", MIN_RATE_LIMIT_DELAY),
        ("Thu Jan  1 00:00:00 1970", MIN_RATE_LIMIT_DELAY),
        ("864000", 864000.0),
    ],
    ids=[
        "missing",
        "empty",
        "unparseable",
        "seconds",
        "zero",
        "negative",
        "past-date",
        "past-date-asctime",
        "ten-days",
    ],
)
def test_rate_limit_delay_follows_retry_after(retry_after: str | None, delay: float) -> None:
    """Tests that the wait is whatever Retry-After asks for, however long, with a minimum and a default without one."""
    response = make_response(429, {} if retry_after is None else {"Retry-After": retry_after})

    assert get_too_many_requests_delay(response) == delay


def test_rate_limit_is_reported_and_holds_back_later_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests that a rate limit is reported with the time it ends, and that a later request waits for it too."""
    on_rate_limit = Mock()
    client, sleeps = make_client(
        monkeypatch,
        [make_response(429, {"Retry-After": "60"}), requests.ConnectionError("refused"), make_response(200)],
        on_rate_limit=on_rate_limit,
    )

    with pytest.raises(Interrupted):
        _ = get(client, giving_up_after(sleeps, 1))

    on_rate_limit.assert_called_once_with(START_TIME + 60.0)
    assert client.rate_limited_until == pytest.approx(START_TIME + 60.0)
    assert sleeps == []

    with pytest.raises(Interrupted):
        _ = get(client, giving_up_after(sleeps, 2))

    assert sleeps == [60.0]


def test_a_shorter_rate_limit_does_not_replace_a_longer_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests that a limit reported to one request is not shortened by a briefer one reported to another."""
    on_rate_limit = Mock()
    client, sleeps = make_client(
        monkeypatch, [make_response(429), make_response(429, {"Retry-After": "1"})], on_rate_limit=on_rate_limit
    )

    # The second request stands in for one that was already in flight when the first was refused.
    assert client._note_rate_limit(make_response(429)) == pytest.approx(DEFAULT_RATE_LIMIT_DELAY)
    assert client._note_rate_limit(make_response(429, {"Retry-After": "1"})) == pytest.approx(DEFAULT_RATE_LIMIT_DELAY)

    assert client.rate_limited_until == pytest.approx(START_TIME + DEFAULT_RATE_LIMIT_DELAY)
    on_rate_limit.assert_called_once_with(START_TIME + DEFAULT_RATE_LIMIT_DELAY)
    assert sleeps == []


@pytest.mark.parametrize(
    ("statuses", "gets", "rate_limited", "delays"),
    [
        # Two requests spaced by request_interval, neither delayed past it.
        ([200, 200], 2, False, 0),
        # A failure retried.
        ([503, 200], 1, False, 1),
        # A 429 retried, then its rate limit waited out.
        ([429, 200], 1, False, 2),
        # A rate limit already in effect waited out.
        ([200], 1, True, 1),
    ],
    ids=["spaced", "retried", "rate-limited", "already-limited"],
)
def test_a_delay_past_the_request_spacing_is_told_of(
    monkeypatch: pytest.MonkeyPatch, statuses: list[int], gets: int, *, rate_limited: bool, delays: int
) -> None:
    """Test that on_delay is told of each retry and rate limit waited out, but not of the usual request spacing."""
    on_delay = Mock()
    outcomes = [make_response(x, {"Retry-After": "7"} if x == 429 else None) for x in statuses]
    until = START_TIME + 45.0 if rate_limited else 0.0
    client, sleeps = make_client(monkeypatch, outcomes, on_delay=on_delay, rate_limited_until=until)

    for _ in range(gets):
        _ = get(client, sleeping(sleeps))

    assert on_delay.call_count == delays


def test_a_rate_limit_from_a_previous_run_holds_back_the_first_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests that a client told of a rate limit already in effect waits for it before sending anything."""
    client, sleeps = make_client(monkeypatch, [make_response(200)], rate_limited_until=START_TIME + 45.0)

    _ = get(client, sleeping(sleeps))

    assert sleeps == [45.0]


def test_an_abandoned_wait_abandons_the_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests that a wait reporting that it was cut short stops the request, whichever wait it was."""
    wait = Mock(return_value=True)
    client, sleeps = make_client(monkeypatch, [make_response(503)] * 2, rate_limited_until=START_TIME + 45.0)

    with pytest.raises(Interrupted):
        _ = get(client, wait)

    wait.assert_called_once_with(45.0)

    client, _ = make_client(monkeypatch, [make_response(503)] * 2)

    with pytest.raises(Interrupted):
        _ = get(client, wait)

    wait.assert_called_with(1.0)
    assert sleeps == []


# A fixed time for interpreting RFC 850 dates, at which "76" is exactly 50 years ahead.
RFC_850_NOW = dt.datetime(2026, 10, 23, 12, tzinfo=dt.UTC)


@pytest.mark.parametrize(
    ("now", "value", "year"),
    [
        (RFC_850_NOW, "Friday, 23-Oct-26 12:00:00 GMT", 2026),
        (RFC_850_NOW, "Wednesday, 01-Jan-70 00:00:00 GMT", 2070),
        (RFC_850_NOW, "Friday, 23-Oct-76 12:00:00 GMT", 2076),
        (RFC_850_NOW, "Friday, 23-Oct-76 12:00:01 GMT", 1976),
        (RFC_850_NOW, "Saturday, 24-Oct-76 00:00:00 GMT", 1976),
        (RFC_850_NOW, "Friday, 01-Jan-99 00:00:00 GMT", 1999),
        (RFC_850_NOW, "Saturday, 01-Jan-00 00:00:00 GMT", 2000),
        # The same day 50 years after a leap day doesn't exist, so the comparison must not construct it.
        (dt.datetime(2024, 2, 29, tzinfo=dt.UTC), "Wednesday, 28-Feb-74 23:59:59 GMT", 2074),
        (dt.datetime(2024, 2, 29, tzinfo=dt.UTC), "Thursday, 01-Mar-74 00:00:00 GMT", 1974),
        # The rule applies across a century boundary, from the current century.
        (dt.datetime(2099, 12, 31, tzinfo=dt.UTC), "Sunday, 01-Jan-50 00:00:00 GMT", 2050),
        (dt.datetime(2099, 12, 31, tzinfo=dt.UTC), "Friday, 01-Jan-49 00:00:00 GMT", 2049),
        (dt.datetime(2100, 1, 1, tzinfo=dt.UTC), "Sunday, 01-Jan-51 00:00:00 GMT", 2051),
        (dt.datetime(2100, 1, 1, tzinfo=dt.UTC), "Thursday, 01-Jan-50 00:00:00 GMT", 2150),
    ],
)
def test_rfc_850_years_are_at_most_50_years_ahead(now: dt.datetime, value: str, year: int) -> None:
    """Tests that a two-digit year is in the current century, unless that puts it more than 50 years ahead."""
    date = parse_http_date(value, now)

    assert date.year == year
    assert date.tzinfo == dt.UTC


@pytest.mark.parametrize(
    ("value", "year"),
    [
        ("Wed, 01 Jan 2070 00:00:00 GMT", 2070),
        ("Wed Jan  1 00:00:00 2070", 2070),
        # Not an HTTP-date, but accepted with the year email.utils gives it.
        ("Thu, 01 Jan 70 00:00:00 GMT", 1970),
    ],
    ids=["imf-fixdate", "asctime", "obsolete-rfc-822"],
)
def test_only_rfc_850_years_depend_on_the_current_time(value: str, year: int) -> None:
    """Tests that the other formats keep the year they were parsed with, whenever they are parsed."""
    for now in (RFC_850_NOW, dt.datetime(2200, 1, 1, tzinfo=dt.UTC)):
        assert parse_http_date(value, now).year == year


@pytest.mark.skipif(
    sys.platform == "win32", reason="Changing the local time zone requires time.tzset(), which Windows lacks"
)
def test_retry_after_date_is_gmt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests that an HTTP-date Retry-After header is correctly interpreted as GMT."""
    # mypy checks a test pytest skips, so on Windows, where this one is, the body is hidden from it.
    if sys.platform != "win32":
        retry_date = dt.datetime.now(tz=dt.UTC) + dt.timedelta(minutes=2)
        response = make_response(429, {"Retry-After": retry_date.strftime("%a, %d %b %Y %H:%M:%S GMT")})

        monkeypatch.setenv("TZ", "America/Los_Angeles")
        time.tzset()

        try:
            delay = get_too_many_requests_delay(response)
        finally:
            monkeypatch.undo()
            time.tzset()

        assert delay == pytest.approx(120, abs=5)


@pytest.mark.skipif(
    sys.platform == "win32", reason="Changing the local time zone requires time.tzset(), which Windows lacks"
)
def test_retry_after_asctime_date_is_gmt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests that an HTTP-date Retry-After header in the asctime format, which names no zone, is interpreted as GMT."""
    # mypy checks a test pytest skips, so on Windows, where this one is, the body is hidden from it.
    if sys.platform != "win32":
        retry_date = dt.datetime.now(tz=dt.UTC) + dt.timedelta(minutes=2)
        response = make_response(429, {"Retry-After": retry_date.strftime("%a %b %d %H:%M:%S %Y")})

        monkeypatch.setenv("TZ", "America/Los_Angeles")
        time.tzset()

        try:
            delay = get_too_many_requests_delay(response)
        finally:
            monkeypatch.undo()
            time.tzset()

        assert delay == pytest.approx(120, abs=5)


def test_requests_are_spaced_by_the_request_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests that consecutive requests wait out the request interval, but a retry's backoff already counts toward it."""
    client, sleeps = make_client(monkeypatch, [make_response(200), make_response(503), make_response(200)])

    _ = get(client, sleeping(sleeps))
    _ = get(client, sleeping(sleeps))

    assert sleeps == [1.0, 1.0]


def test_await_ready_does_not_claim_the_next_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests that waiting until a request could be sent leaves the turn for the request itself."""
    client, sleeps = make_client(monkeypatch, [make_response(200), make_response(200)])

    _ = get(client, sleeping(sleeps))
    client.await_ready(sleeping(sleeps))
    _ = get(client, sleeping(sleeps))

    assert sleeps == [1.0]


def test_a_rate_limit_received_while_awaiting_a_turn_is_honored(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests that a request waiting for its turn still waits for a rate limit another thread noted in the meantime."""
    client, sleeps = make_client(
        monkeypatch, [make_response(200), make_response(429, {"Retry-After": "60"}), make_response(200)]
    )
    send: Callable[..., requests.Response] = client.session.request
    sent_at: list[float] = []

    def recording_send(*args: object, **kwargs: object) -> requests.Response:
        sent_at.append(time.time())
        return send(*args, **kwargs)

    def other_thread_request() -> None:
        with pytest.raises(Interrupted):
            _ = get(client, giving_up_after(sleeps, 1))

    def wait(delay: float) -> bool:
        if len(sent_at) == 1:
            other = threading.Thread(target=other_thread_request)
            other.start()
            other.join()

        sleeps.append(delay)
        return False

    monkeypatch.setattr(client.session, "request", recording_send)
    _ = get(client, sleeping(sleeps))
    rate_limited_at = START_TIME + sum(sleeps)
    _ = get(client, wait)

    assert len(sent_at) == 3
    assert sent_at[2] >= client.rate_limited_until
    assert client.rate_limited_until >= rate_limited_at + 60.0
