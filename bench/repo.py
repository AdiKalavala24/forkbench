"""Benchmark workload: a Python repo as shared context, plus ground-truth questions about it."""
from __future__ import annotations

import ast
import random
from collections import Counter
from pathlib import Path

KINDS = ["file_of", "nparams", "default"]


def load_repo(path: str, subdir: str = "src/requests") -> tuple[str, list[tuple[str, str]]]:
  """Return (concatenated text, [(relpath, source)]) for every .py file under path/subdir."""
  root = Path(path)
  items = []
  for f in sorted((root / subdir).rglob("*.py")):
    items.append((f.relative_to(root).as_posix(), f.read_text(encoding="utf-8", errors="replace")))
  text = "\n\n".join(f"### FILE: {rel}\n{src}" for rel, src in items)
  return text, items


def _nparams(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
  a = fn.args
  return len(a.posonlyargs) + len(a.args) + len(a.kwonlyargs)


def _first_literal_default(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[str, str] | None:
  a = fn.args
  positional = a.posonlyargs + a.args
  pairs = list(zip(positional[len(positional) - len(a.defaults):], a.defaults))
  pairs += [(arg, d) for arg, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None]
  for arg, d in pairs:
    if isinstance(d, ast.Constant) and d.value is not None:
      value = d.value if isinstance(d.value, str) else repr(d.value)
      return arg.arg, value
  return None


def make_questions(items: list[tuple[str, str]], n: int, seed: int = 0) -> list[dict]:
  """Generate n ground-truth questions about module-level functions with repo-unique names."""
  counts: Counter[str] = Counter()
  funcs = []
  for rel, src in items:
    tree = ast.parse(src)
    for node in ast.walk(tree):
      if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        counts[node.name] += 1
    for node in tree.body:
      if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        funcs.append((rel, node))
  funcs = [(rel, fn) for rel, fn in funcs if counts[fn.name] == 1]

  rng = random.Random(seed)
  # Separate pools: a kind with few candidates must not use up functions the other kinds need.
  pools = {
    "file_of": list(funcs),
    "nparams": list(funcs),
    "default": [(rel, fn) for rel, fn in funcs if _first_literal_default(fn) is not None],
  }
  for pool in pools.values():
    rng.shuffle(pool)

  used: set[str] = set()

  def draw(kind: str):
    pool = pools[kind]
    while pool:
      rel, fn = pool.pop()
      if fn.name not in used:
        used.add(fn.name)
        return rel, fn
    return None

  questions = []
  for i in range(n):
    kind = KINDS[i % len(KINDS)]
    picked = draw(kind)
    if picked is None and kind != "file_of":
      kind, picked = "file_of", draw("file_of")
    if picked is None:
      break
    rel, fn = picked
    qid = f"[q{len(questions):02d}]"
    if kind == "file_of":
      text = f"{qid} In which file is the function `{fn.name}` defined? Answer with the path exactly as it appears after '### FILE:'."
      answer = rel
    elif kind == "nparams":
      text = (f"{qid} How many parameters does the function `{fn.name}` take, counting positional and keyword-only "
              f"parameters but not *args or **kwargs? Answer with a single number.")
      answer = str(_nparams(fn))
    else:
      param, answer = _first_literal_default(fn)
      text = f"{qid} What is the default value of the parameter `{param}` of the function `{fn.name}`? Answer with the literal value only."
    questions.append({"id": qid, "kind": kind, "func": fn.name, "file": rel, "text": text, "answer": answer})
  return questions


def norm(s: str) -> str:
  s = s.strip().lower()
  prev = None
  while s != prev:
    prev = s
    s = s.strip().strip("`'\"").rstrip(".").strip()
  return s


def build_brief(items: list[tuple[str, str]]) -> str:
  """Deterministic lossy digest: each file and its top-level names, no signatures or bodies."""
  lines = ["Repository digest (top-level names per file; signatures and code omitted):"]
  for rel, src in items:
    names = []
    for node in ast.parse(src).body:
      if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        names.append(node.name)
      elif isinstance(node, ast.Assign):
        names += [t.id for t in node.targets if isinstance(t, ast.Name)]
    lines.append(f"- {rel}: {', '.join(names) if names else '(no top-level names)'}")
  return "\n".join(lines)
