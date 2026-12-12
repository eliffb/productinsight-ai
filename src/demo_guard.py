"""Spend guard for the public demo (``DEMO_MODE=1``).

Every Gemini-backed answer costs money, so the public deployment meters them per client IP and globally per UTC day.
When a budget is used up the app does NOT error out: it silently degrades to the offline retriever (BM25 + rule-based
filters, no API call), so visitors always get an answer. Counters are persisted to a small JSON file so a restart
does not reset the budget.
"""
import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from typing import Callable, Optional


def _utc_day() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class DemoGuard:
    def __init__(
        self,
        path: str,
        per_ip_daily: int = 15,
        global_daily: int = 300,
        today: Callable[[], str] = _utc_day,
    ):
        self.path = path
        self.per_ip_daily = per_ip_daily
        self.global_daily = global_daily
        self._today = today
        self._lock = threading.Lock()

    def _load(self) -> dict:
        try:
            with open(self.path, encoding="utf-8") as fh:
                state = json.load(fh)
        except (OSError, ValueError):
            state = {}
        if state.get("day") != self._today():
            state = {"day": self._today(), "total": 0, "ips": {}}
        return state

    def _save(self, state: dict) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(self.path) or ".")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(state, fh)
        os.replace(tmp, self.path)

    def allow(self, ip: Optional[str]) -> bool:
        """Count one LLM-backed answer for ``ip``; False when the per-IP or global daily budget is exhausted."""
        key = ip or "unknown"
        with self._lock:
            state = self._load()
            if state["total"] >= self.global_daily or state["ips"].get(key, 0) >= self.per_ip_daily:
                return False
            state["total"] += 1
            state["ips"][key] = state["ips"].get(key, 0) + 1
            self._save(state)
            return True

    def remaining(self, ip: Optional[str]) -> int:
        state = self._load()
        return max(0, min(self.global_daily - state["total"], self.per_ip_daily - state["ips"].get(ip or "unknown", 0)))
