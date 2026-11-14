"""Naive sub-agent spawners used as baselines against forking."""
from __future__ import annotations

from forkrt.runtime import ChildSpec, Node, Spawner
from forkrt.types import Tool, model_call, user_result, user_text

READ_REPO = Tool("read_repo", "Return the full source of the repository under study.", {"type": "object", "properties": {}})

ANSWER_INSTRUCTION = "Reply with only the final answer, no explanation."


class RereadSpawner(Spawner):
  """Each child starts fresh with its question and re-reads the whole repo.

  The question comes first, so no two children share a prefix beyond the
  system prompt and tools: every child pays full price for the repo.
  """

  def __init__(self, repo_text: str):
    self.repo_text = repo_text

  def children(self, parent: Node, directives: list[str]) -> list[ChildSpec]:
    return [
      ChildSpec(
        history=[
          user_text(f"{d}\n{ANSWER_INSTRUCTION}"),
          model_call(READ_REPO.name, {}),
          user_result(READ_REPO.name, {"repo": self.repo_text}),
        ],
        shared_msgs=[],
      )
      for d in directives
    ]


class BriefSpawner(Spawner):
  """Each child gets a short lossy digest of the repo plus its question."""

  def __init__(self, brief: str):
    self.brief = brief

  def children(self, parent: Node, directives: list[str]) -> list[ChildSpec]:
    return [ChildSpec(history=[user_text(f"{self.brief}\n\n{d}\n{ANSWER_INSTRUCTION}")], shared_msgs=[]) for d in directives]
