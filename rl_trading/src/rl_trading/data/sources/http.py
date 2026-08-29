from __future__ import annotations
import time
import requests

def get_json(url: str, *, headers=None, params=None, timeout: float = 30.0, attempts: int = 5):
    last = None
    for attempt in range(attempts):
        try:
            response = requests.get(url, headers=headers, params=params, timeout=timeout)
            if response.status_code == 429 or response.status_code >= 500:
                response.raise_for_status()
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            last = exc
            if attempt + 1 == attempts:
                raise
            time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(str(last))
