"""The guards are the house rules made mechanical. A guard that has never gone
red is a guess, so each check is tested in BOTH directions: it must fail the
violation, and it must pass the legitimate code it is easily confused with.

The file under test lives in .github/ (maintainer-only), not on the import path.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUARDS = ROOT / ".github" / "scripts" / "guards.py"

_spec = importlib.util.spec_from_file_location("guards", GUARDS)
guards = importlib.util.module_from_spec(_spec)
sys.modules["guards"] = guards
_spec.loader.exec_module(guards)


def write(root: Path, rel: str, src: str) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(src, encoding="utf-8")
    return p


# --- no-judge -------------------------------------------------------------


def test_no_judge_catches_a_model_import_in_the_scorer(tmp_path):
    write(tmp_path, "score/grade.py", "import openai\n")
    bad = guards.check_no_judge(tmp_path)
    assert any("openai" in b for b in bad)


def test_no_judge_catches_an_identifier_called_judge(tmp_path):
    write(tmp_path, "score/grade.py", "def judge_answer(a, b):\n    return a == b\n")
    bad = guards.check_no_judge(tmp_path)
    assert any("judge_answer" in b for b in bad)


def test_no_judge_allows_prose_about_the_rule(tmp_path):
    # The docstring SAYS judge. It does not BE one. NAME tokens only.
    write(tmp_path, "score/grade.py", '"""No LLM judge. Ever."""\n# not a judge either\n')
    assert guards.check_no_judge(tmp_path) == []


def test_the_reader_may_name_a_runtime_because_it_answers_and_never_judges(tmp_path):
    write(tmp_path, "score/read.py", "OLLAMA = 'http://localhost:11434/api/generate'\n")
    assert guards.check_no_judge(tmp_path) == []


def test_the_reader_may_not_judge_either(tmp_path):
    write(tmp_path, "score/read.py", "def judge(a):\n    return a\n")
    assert any("judge" in b for b in guards.check_no_judge(tmp_path))


@pytest.mark.parametrize(
    "syn",
    ["adjudicate", "arbitrate", "llm_grade", "llm_match", "semantic_match",
     "llm_score", "gpt_call", "claude_grade"],
)
def test_no_judge_catches_a_renamed_judge(tmp_path, syn):
    # A rename to any synonym must not walk past the check. `def judge` was the only
    # thing the old grep caught; `def adjudicate` sailed through.
    write(tmp_path, "score/grade.py", f"def {syn}(a, b):\n    return a == b\n")
    assert any(syn in b for b in guards.check_no_judge(tmp_path)), syn


def test_no_judge_and_purity_catch_the_adjudicate_curl_evasion(tmp_path):
    # THE DEMONSTRATED EVASION. A function `adjudicate(pred, gold)` that shells out
    # to `curl https://api.openai.com/...` passed BOTH old guards with exit 0.
    write(
        tmp_path,
        "score/grade.py",
        "import subprocess\n"
        "def adjudicate(pred, gold):\n"
        "    return subprocess.run(\n"
        "        ['curl', '-sS', 'https://api.openai.com/v1/chat/completions'],\n"
        "        capture_output=True,\n"
        "    )\n",
    )
    nj = guards.check_no_judge(tmp_path)
    pur = guards.check_purity(tmp_path)
    # no-judge fails three ways: the judge-synonym identifier, the subprocess escape
    # import, and the hosted-LLM URL literal.
    assert any("adjudicate" in b for b in nj), nj
    assert any("subprocess" in b for b in nj), nj
    assert any("api.openai.com" in b for b in nj), nj
    # purity fails on the hosted-LLM host named in a non-reader scoring-path file.
    assert any("api.openai.com" in b for b in pur), pur


def test_no_judge_and_purity_catch_a_raw_socket_to_a_hosted_api(tmp_path):
    # The other half of the demonstrated class: a raw socket to a hosted API,
    # bypassing urllib entirely.
    write(
        tmp_path,
        "score/grade.py",
        "import socket\n"
        "def grade(pred, gold):\n"
        "    s = socket.create_connection(('api.anthropic.com', 443))\n"
        "    return s\n",
    )
    nj = guards.check_no_judge(tmp_path)
    pur = guards.check_purity(tmp_path)
    assert any("socket" in b for b in nj), nj       # escape-import ban (no-judge)
    assert any("socket" in b for b in pur), pur      # network-stdlib ban (purity)


def test_no_judge_bans_dynamic_import_and_ctypes_escape_hatches(tmp_path):
    write(tmp_path, "score/grade.py", "import importlib\nimport ctypes\n")
    nj = guards.check_no_judge(tmp_path)
    assert any("importlib" in b for b in nj), nj
    assert any("ctypes" in b for b in nj), nj


def test_the_reader_may_still_answer_over_local_urllib(tmp_path):
    # The hardening must not close the ONE sanctioned door: read.py reaching the
    # LOCAL runtime over stdlib urllib. Clean current code still PASSES.
    write(
        tmp_path,
        "score/read.py",
        "import urllib.request\n"
        "HOST = 'http://localhost:11434'\n"
        "def answer(context, question):\n"
        "    return urllib.request.urlopen(HOST).read()\n",
    )
    assert guards.check_no_judge(tmp_path) == []
    assert guards.check_purity(tmp_path) == []


# --- purity ---------------------------------------------------------------


def test_purity_rejects_a_third_party_import_in_the_scoring_path(tmp_path):
    write(tmp_path, "gen/facts.py", "import numpy\n")
    assert any("numpy" in b for b in guards.check_purity(tmp_path))


def test_purity_rejects_network_stdlib_outside_the_reader(tmp_path):
    write(tmp_path, "gen/facts.py", "import urllib.request\n")
    assert any("urllib" in b for b in guards.check_purity(tmp_path))


def test_purity_allows_stdlib_urllib_in_the_reader_pointed_at_localhost(tmp_path):
    write(
        tmp_path,
        "score/read.py",
        "import urllib.request\nURL = 'http://127.0.0.1:11434/api/generate'\n",
    )
    assert guards.check_purity(tmp_path) == []


def test_purity_rejects_a_hosted_reader(tmp_path):
    # A hosted API is not reproducible, so it is not permitted -- SPEC.md sec. 5.
    write(
        tmp_path,
        "score/read.py",
        "import urllib.request\nURL = 'https://api.openai.com/v1/chat'\n",
    )
    assert any("api.openai.com" in b for b in guards.check_purity(tmp_path))


# --- determinism ----------------------------------------------------------


@pytest.mark.parametrize(
    "src, needle",
    [
        ("import time\nt = time.time()\n", "time.time"),
        ("import random\nx = random.shuffle([1])\n", "random.shuffle"),
        ("from random import choice\nx = choice([1])\n", "choice"),
        ("import datetime\nx = datetime.datetime.now()\n", "now"),
        ("import secrets\nx = secrets.token_hex()\n", "secrets.token_hex"),
        ("import uuid\nx = uuid.uuid4()\n", "uuid.uuid4"),
        ("from pathlib import Path\nfor p in Path('.').iterdir():\n    pass\n", "sorted"),
        ("import glob\nfor p in glob.glob('*'):\n    pass\n", "sorted"),
    ],
)
def test_determinism_catches_the_bytes_wandering(tmp_path, src, needle):
    write(tmp_path, "gen/render.py", src)
    bad = guards.check_determinism(tmp_path)
    assert any(needle in b for b in bad), bad


def test_determinism_allows_a_seeded_rng_and_sorted_iteration(tmp_path):
    # random.Random(seed) IS the contract: score = f(bundle, corpus, seed, bench_version).
    write(
        tmp_path,
        "gen/render.py",
        "import random\n"
        "from pathlib import Path\n"
        "def render(seed, out):\n"
        "    rng = random.Random(seed)\n"
        "    return [rng.choice(['a', 'b'])] + sorted(out.iterdir())\n",
    )
    assert guards.check_determinism(tmp_path) == []


def test_determinism_scans_spec_a_clock_in_a_spec_file_is_flagged(tmp_path):
    # BUG 4: spec/ is in the scoring path -- it owns tokens.py (the token
    # denominator) and okf.py (the bundle walk) -- but the old check iterated only
    # ("gen", "score"), so a clock injected into a spec/ file merged green.
    write(tmp_path, "spec/tokens.py", "import time\nt = time.time()\n")
    bad = guards.check_determinism(tmp_path)
    assert any("time.time" in b for b in bad), bad


def test_determinism_flags_an_unsorted_walk_in_a_spec_file(tmp_path):
    write(tmp_path, "spec/okf.py",
          "from pathlib import Path\nfor p in Path('.').rglob('*'):\n    pass\n")
    bad = guards.check_determinism(tmp_path)
    assert any("sorted" in b for b in bad), bad


def test_determinism_allows_a_walk_sorted_through_a_generator_expression(tmp_path):
    # spec/okf.py's REAL pattern: the rglob is inside a genexpr inside sorted(), so
    # it IS sorted and must pass. The old immediate-parent check would falsely flag
    # it the moment spec/ was scanned; the ancestor walk recognises it.
    write(
        tmp_path,
        "spec/okf.py",
        "from pathlib import Path\n"
        "def walk(root):\n"
        "    return sorted((f for f in root.rglob('*') if f.is_file()), key=lambda f: f.name)\n",
    )
    assert guards.check_determinism(tmp_path) == []


# --- sensitive paths ------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "score/grade.py",
        "score/nested/deep.py",
        "gen/facts.py",
        "spec/types.py",
        "corpora/synthetic/answer_key.json",
        ".github/workflows/ci.yml",
        ".github/CODEOWNERS",
        "Makefile",
        "pyproject.toml",
    ],
)
def test_a_stranger_may_not_touch_the_scorer(path):
    assert guards.check_sensitive("randomminer", [path]), path


@pytest.mark.parametrize(
    "path",
    ["compile/locate.py", "compile/emit.py", "corpora/rfcs/doc1.txt", "docs/MINING.md", "README.md"],
)
def test_the_submission_surface_is_open(path):
    # This half is the product. It must merge without a maintainer, or the repo
    # cannot be mined -- docs/MINING.md, "Saying this correctly".
    assert guards.check_sensitive("randomminer", [path]) == []


def test_the_maintainer_may_touch_the_scorer():
    assert guards.check_sensitive("plind-junior", ["score/grade.py"]) == []


# --- the guards must pass on the repo they guard ---------------------------


def test_this_repo_passes_its_own_house_rules():
    assert guards.check_no_judge(ROOT) == []
    assert guards.check_purity(ROOT) == []
    assert guards.check_determinism(ROOT) == []
