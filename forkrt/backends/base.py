"""Backend interface every provider adapter implements."""
from __future__ import annotations

from forkrt.types import Msg, PrefixHandle, Request, Response, Tool


class Backend:
  model: str = ""
  supports_explicit: bool = False
  # Set by open_prefix when it returns None, so callers can report why.
  last_prefix_error: str | None = None

  async def generate(self, req: Request) -> Response:
    raise NotImplementedError

  async def open_prefix(self, system: str, msgs: list[Msg], tools: list[Tool], ttl_s: int) -> PrefixHandle | None:
    """Pin system + tools + msgs as an explicit cache. None means unavailable."""
    self.last_prefix_error = "explicit caching not supported by this backend"
    return None

  async def close_prefix(self, h: PrefixHandle) -> None:
    return None
