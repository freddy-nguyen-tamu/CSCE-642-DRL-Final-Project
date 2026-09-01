from __future__ import annotations

import time
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import requests


_SECRET_QUERY_KEYS = {
    "api_key",
    "apikey",
    "access_token",
    "token",
    "secret",
    "client_secret",
}


def _redact_url(url: str) -> str:
    """Keep request diagnostics useful without leaking query-string secrets."""
    parts = urlsplit(url)
    query = parse_qsl(
        parts.query,
        keep_blank_values=True,
    )
    redacted = [
        (
            key,
            "***"
            if key.lower() in _SECRET_QUERY_KEYS
            else value,
        )
        for key, value in query
    ]
    return urlunsplit(
        (
            parts.scheme,
            parts.netloc,
            parts.path,
            urlencode(redacted),
            parts.fragment,
        )
    )


def _raise_for_status_safely(
    response: requests.Response,
) -> None:
    if response.status_code < 400:
        return

    safe_url = _redact_url(response.url)
    reason = response.reason or "HTTP Error"
    raise requests.HTTPError(
        (
            f"{response.status_code} {reason} "
            f"for url: {safe_url}"
        ),
        response=response,
        request=response.request,
    )


def get_json(
    url: str,
    *,
    headers=None,
    params=None,
    timeout: float = 30.0,
    attempts: int = 5,
):
    if attempts < 1:
        raise ValueError("attempts must be positive")

    last: requests.RequestException | None = None

    for attempt in range(attempts):
        try:
            response = requests.get(
                url,
                headers=headers,
                params=params,
                timeout=timeout,
            )
        except requests.RequestException as exc:
            last = exc
        else:
            if 400 <= response.status_code < 500 and response.status_code != 429:
                _raise_for_status_safely(response)

            if response.status_code == 429 or response.status_code >= 500:
                try:
                    _raise_for_status_safely(response)
                except requests.RequestException as exc:
                    last = exc
            else:
                return response.json()

        if attempt + 1 == attempts:
            if last is not None:
                raise last
            raise RuntimeError("HTTP request failed without an exception")

        time.sleep(
            min(
                2 ** attempt,
                8,
            )
        )

    raise RuntimeError("HTTP retry loop exited unexpectedly")
