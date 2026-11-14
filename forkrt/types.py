"""Provider-neutral message, tool, usage and request types."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Literal

PartKind = Literal["text", "call", "result"]
Role = Literal["user", "model"]


@dataclass
class Part:
  kind: PartKind
  text: str = ""
  name: str = ""
  args: dict[str, Any] = field(default_factory=dict)
  result: Any = None


@dataclass
class Msg:
  role: Role
  parts: list[Part]
  # Provider-native object for model turns (e.g. Gemini Content with thought
  # signatures) so it can be sent back verbatim.
  raw: Any = None


def user_text(text: str) -> Msg:
  return Msg("user", [Part("text", text=text)])


def model_call(name: str, args: dict[str, Any]) -> Msg:
  return Msg("model", [Part("call", name=name, args=args)])


def user_result(name: str, result: Any) -> Msg:
  return Msg("user", [Part("result", name=name, result=result)])


def render(part: Part) -> str:
  """Canonical string form of a part, used for hashing and token estimates."""
  if part.kind == "text":
    return part.text
  if part.kind == "call":
    return f"<call {part.name} {json.dumps(part.args, sort_keys=True)}>"
  return f"<result {part.name} {json.dumps(part.result, sort_keys=True, default=str)}>"


@dataclass
class Tool:
  name: str
  description: str
  parameters: dict[str, Any]


@dataclass
class Usage:
  input_uncached: int = 0
  input_cached: int = 0
  cache_write: int = 0
  output: int = 0

  def __add__(self, other: Usage) -> Usage:
    return Usage(
      self.input_uncached + other.input_uncached,
      self.input_cached + other.input_cached,
      self.cache_write + other.cache_write,
      self.output + other.output,
    )

  @property
  def input_total(self) -> int:
    return self.input_uncached + self.input_cached + self.cache_write


@dataclass
class PrefixHandle:
  name: str
  n_msgs: int
  tokens: int
  created: float = field(default_factory=time.monotonic)


@dataclass
class Request:
  system: str
  msgs: list[Msg]
  tools: list[Tool]
  max_tokens: int = 1024
  prefix: PrefixHandle | None = None
  tag: str = ""


@dataclass
class Response:
  parts: list[Part]
  usage: Usage
  latency_s: float = 0.0
  retries: int = 0
  backoff_s: float = 0.0
  raw: Any = None
