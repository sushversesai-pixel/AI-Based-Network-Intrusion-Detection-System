"""Small helpers shared by the test modules."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, TypeVar

T = TypeVar("T")


def wait_for(predicate: Callable[[], Any], *, timeout: float = 180.0, interval: float = 0.2, message: str = "condition") -> Any:
    """Poll ``predicate`` until it returns a truthy value or the timeout elapses."""
    deadline = time.monotonic() + timeout
    last: Any = None
    while time.monotonic() < deadline:
        last = predicate()
        if last:
            return last
        time.sleep(interval)
    raise AssertionError(f"Timed out after {timeout:.0f}s waiting for {message}. Last value: {last!r}")


def wait_for_job(client, path: str, headers: dict[str, str], *, timeout: float = 240.0, done=lambda data: not data.get("state", {}).get("running")) -> dict:
    """Poll a background job endpoint (training or simulation) until it is no longer running."""
    import httpx  # noqa: F401 - only to make sure the dependency error surfaces early

    def check() -> Any:
        resp = client.get(path, headers=headers)
        assert resp.status_code == 200, resp.text
        data = resp.json()
        return data if done(data) else None

    return wait_for(check, timeout=timeout, interval=0.25, message=f"{path} to finish")


def read_csv_header(path: Path, encoding: str = "utf-8-sig") -> list[str]:
    import csv

    with open(path, "r", encoding=encoding, newline="") as fh:
        return next(csv.reader(fh))
