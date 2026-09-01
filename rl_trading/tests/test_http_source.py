from __future__ import annotations

import requests

from rl_trading.data.sources import http


class _FakeResponse:
    def __init__(
        self,
        status_code: int,
        url: str,
        payload: dict | None = None,
        *,
        reason: str = "Error",
    ) -> None:
        self.status_code = status_code
        self.url = url
        self.reason = reason
        self.request = None
        self._payload = payload or {}

    def json(self):
        return self._payload


def test_get_json_redacts_api_key_and_does_not_retry_bad_request(
    monkeypatch,
) -> None:
    calls = []

    def fake_get(
        url,
        *,
        headers=None,
        params=None,
        timeout=None,
    ):
        calls.append((url, params))
        return _FakeResponse(
            400,
            (
                "https://api.example.test/data"
                "?series_id=DFF"
                "&api_key=supersecret"
            ),
            reason="Bad Request",
        )

    monkeypatch.setattr(
        http.requests,
        "get",
        fake_get,
    )

    try:
        http.get_json(
            "https://api.example.test/data",
            params={
                "series_id": "DFF",
                "api_key": "supersecret",
            },
            attempts=5,
        )
    except requests.HTTPError as exc:
        message = str(exc)
    else:
        raise AssertionError("Expected HTTPError")

    assert len(calls) == 1
    assert "supersecret" not in message
    assert "series_id=DFF" in message
    assert "api_key=" in message


def test_get_json_retries_server_error_then_succeeds(
    monkeypatch,
) -> None:
    responses = [
        _FakeResponse(
            500,
            "https://api.example.test/data",
            reason="Server Error",
        ),
        _FakeResponse(
            200,
            "https://api.example.test/data",
            {"ok": True},
            reason="OK",
        ),
    ]

    monkeypatch.setattr(
        http.requests,
        "get",
        lambda *args, **kwargs: responses.pop(0),
    )
    monkeypatch.setattr(
        http.time,
        "sleep",
        lambda *_: None,
    )

    assert http.get_json(
        "https://api.example.test/data",
        attempts=2,
    ) == {"ok": True}
