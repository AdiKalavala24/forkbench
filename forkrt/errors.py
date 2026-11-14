"""Classify provider errors that make retrying, or continuing a sweep, pointless.

Duck-typed on an integer `.code` attribute (google-genai APIError has one) and
the error message, so callers need no provider SDK import.
"""
from __future__ import annotations

import re

DAILY_QUOTA = re.compile(r"per[\s_-]?day|\bRPD\b", re.I)
INVALID_KEY = re.compile(r"api[\s_-]?key[\s_-]?(not[\s_-]?valid|invalid)|invalid[\s_-]api[\s_-]?key", re.I)


class BudgetExceeded(RuntimeError):
  """Raised when a run would go past the sweep's --max-calls budget."""


def status_code(e: BaseException) -> int | None:
  code = getattr(e, "code", None)
  return code if isinstance(code, int) else None


def is_daily_quota(e: BaseException) -> bool:
  return status_code(e) == 429 and bool(DAILY_QUOTA.search(str(e)))


def fatal_reason(e: BaseException, model: str = "") -> str | None:
  """A human-readable cause if no further run can succeed, else None."""
  if isinstance(e, BudgetExceeded):
    return f"call budget exhausted: {e}"
  code = status_code(e)
  if code == 400 and INVALID_KEY.search(str(e)):
    return "the API key was rejected (HTTP 400 invalid key): check GEMINI_API_KEY"
  if code == 401:
    return "authentication failed (HTTP 401): GEMINI_API_KEY is missing, invalid or expired"
  if code == 403:
    return ("permission denied (HTTP 403): the key cannot use this model or API, or the Generative "
            "Language API is not enabled for its project")
  if code == 404:
    return f"model or resource not found (HTTP 404): '{model}' is misspelled, retired or not available to this key"
  if is_daily_quota(e):
    return "daily quota exhausted (HTTP 429, per-day limit): retrying cannot succeed until the quota resets"
  return None
