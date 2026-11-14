from bench.repo import build_brief, make_questions, norm

ITEMS = [
  ("pkg/a.py", "def alpha(x, y=3, *args, z='hi', **kw):\n  pass\n\ndef dup():\n  pass\n\nclass C:\n  def beta(self):\n    pass\n"),
  ("pkg/b.py", "def dup():\n  pass\n\ndef beta(a):\n  pass\n\ndef gamma(a, b=None, *, c):\n  pass\n\nZ = 1\n"),
]


def test_questions_use_unique_module_level_functions():
  qs = make_questions(ITEMS, 10, seed=0)
  # dup is defined twice and beta is also a method name, so only alpha and gamma qualify.
  assert sorted(q["func"] for q in qs) == ["alpha", "gamma"]
  assert all(q["text"].startswith(q["id"]) for q in qs)
  by = {q["func"]: q for q in qs}
  assert by["alpha"]["kind"] == "file_of" or by["gamma"]["kind"] == "file_of"


def test_nparams_and_default_answers():
  qs = make_questions(ITEMS * 1, 30, seed=3)
  for q in qs:
    if q["kind"] == "nparams":
      assert q["answer"] == {"alpha": "3", "gamma": "3"}[q["func"]]
    if q["kind"] == "default":
      assert (q["func"], q["answer"]) == ("alpha", "3")


def test_default_pool_exhaustion_falls_back_to_file_of():
  items = [("m.py", "".join(f"def f{i}(a, b):\n  pass\n" for i in range(9)))]
  qs = make_questions(items, 9, seed=1)
  assert len(qs) == 9
  assert not any(q["kind"] == "default" for q in qs)
  assert sum(q["kind"] == "file_of" for q in qs) == 6


def test_norm_and_brief():
  assert norm(" `'UTF-8'`. ") == "utf-8"
  brief = build_brief(ITEMS)
  assert "pkg/a.py: alpha, dup, C" in brief and "pkg/b.py: dup, beta, gamma, Z" in brief
  assert "def " not in brief


def test_naive_spawners_share_no_prefix():
  from bench.spawners import BriefSpawner, RereadSpawner
  from forkrt.runtime import Node
  from forkrt.types import render

  parent = Node(id="root", depth=0, history=[])
  for spawner in (RereadSpawner("REPO"), BriefSpawner("BRIEF")):
    specs = spawner.children(parent, ["[q00] one", "[q01] two"])
    assert [s.shared_msgs for s in specs] == [[], []]
    firsts = [render(s.history[0].parts[0]) for s in specs]
    assert firsts[0] != firsts[1] and "[q00]" in firsts[0]
  reread = RereadSpawner("REPO").children(parent, ["[q00] one"])[0]
  assert reread.history[-1].parts[0].result == {"repo": "REPO"}
