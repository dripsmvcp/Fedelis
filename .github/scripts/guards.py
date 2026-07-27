#!/usr/bin/env python3
"""The house rules, as machine checks.

Every rule enforced here is stated as a promise in CLAUDE.md or docs/SPEC.md. A
promise that is not a check is a promise that is already broken -- so each one
is a check, run by .github/workflows/ci.yml and by `make lint`. Both call this
file, so local and CI cannot drift.

    no-judge      no LLM judge in the scoring path. EVER. (CLAUDE.md)
    purity        spec/ score/ gen/ are stdlib-only and offline. (SPEC.md sec. 5)
    determinism   no clock, no unseeded RNG, no unsorted iteration in gen/ score/
    sensitive     a non-maintainer may not touch the scorer. (MINING.md)

Maintainer-only, and stdlib-only, for the same reason as everything else it
guards: a contributor edit to the guard can never be trusted by the guard.

Usage:
    guards.py [no-judge|purity|determinism|all] [--root DIR]
    guards.py sensitive --author LOGIN --changed FILE
"""

from __future__ import annotations

import argparse
import ast
import io
import re
import sys
import tokenize
from fnmatch import fnmatch
from pathlib import Path

MAINTAINERS = frozenset({"plind-junior"})

# The scoring path. Nothing here may call a model that exercises judgement,
# import a third-party package, touch the network, or vary between two runs.
SCORING_PATH = ("spec", "score", "gen")

# THE ONE EXCEPTION, and it is narrow. score/read.py drives the frozen reader:
# the reader ANSWERS held-out questions (SPEC.md sec. 3 step 3); it never JUDGES
# anything (step 4 is mechanical string matching). read.py is therefore allowed
# to name a model runtime and to open a socket -- to localhost, and to nothing
# else. It is NOT exempt from stdlib-only: it reaches the local runtime over
# stdlib urllib, not a vendor SDK.
#
# read.py ANSWERS (localhost reader); it must never JUDGE. The urllib + loopback
# exemption is granted ONLY because it answers; a hosted host or a judge-synonym
# identifier here still fails the checks above, and CODEOWNERS on score/ is the
# real backstop -- a static guard cannot stop a contributor who calls the
# sanctioned local reader to grade instead of to answer.
READER = "score/read.py"

# Import roots that mean "a model is being called here".
MODEL_RUNTIMES = frozenset({
    "ollama", "openai", "anthropic", "transformers", "torch", "vllm",
    "llama_cpp", "llama_cpp_python", "litellm", "langchain", "langchain_core",
    "langchain_openai", "huggingface_hub", "sentence_transformers", "cohere",
    "mistralai", "groq", "replicate", "together", "google", "genai",
    "guidance", "outlines", "dspy", "instructor",
})

# Stdlib that can reach off-box. Banned in the scoring path except in the reader.
NETWORK_STDLIB = frozenset({
    "urllib", "http", "socket", "ssl", "ftplib", "smtplib", "poplib",
    "imaplib", "telnetlib", "xmlrpc", "webbrowser",
})

# Import roots that let scoring-path code phone out of the box or dodge this very
# static scan: shell out to `curl` (subprocess), FFI into a shared library
# (ctypes), dynamically import a runtime the AST scan cannot see (importlib), or
# open a raw connection to a hosted API (socket / http.client / urllib / ftplib).
# Banned everywhere in the scoring path EXCEPT the reader -- which reaches the
# LOCAL pinned runtime over stdlib urllib and is checked for loopback separately.
# This is what closes the DEMONSTRATED evasion: a grade function that did
# `subprocess.run(["curl", "https://api.openai.com/...", ...])` passed the old
# grep-only guard with exit 0.
ESCAPE_IMPORTS = frozenset({
    "subprocess", "ctypes", "importlib", "socket", "http", "urllib", "ftplib",
})

# Judge by any other name is still a judge. Substring, case-insensitive, matched
# against NAME tokens only (a docstring that SAYS "no judge" is fine; a function
# that IS one is not). Broadened past the literal "judge" so a rename to
# `adjudicate` / `arbitrate` / `llm_grade` / `semantic_match` does not walk past
# the check. `gpt` and `claude_` catch a vendor model smuggled in as an
# identifier. HONEST LIMIT: a determined contributor can still smuggle judgement
# past any static check -- e.g. by calling the sanctioned local reader to GRADE
# rather than to ANSWER. This raises the cost and catches the obvious evasions;
# the real backstop is CODEOWNERS on score/ (docs/MINING.md). Do not overclaim it.
JUDGE_SYNONYMS = (
    "judge", "adjudicat", "arbitrat", "llm_match", "llm_grade",
    "semantic_match", "llm_score", "gpt", "claude_",
)

# Hosted-LLM API hosts. A URL literal naming any of these in the scoring path is a
# hosted model in the scoring path: not reproducible (its weights move under you),
# and not permitted (SPEC.md sec. 5). Scanned in EVERY scoring-path file, not just
# the reader. The reader is additionally held to loopback-only, below.
HOSTED_LLM_HOSTS = frozenset({
    "api.openai.com", "api.anthropic.com", "generativelanguage.googleapis.com",
    "api.cohere.ai", "api.cohere.com", "api.mistral.ai", "api.groq.com",
    "api.together.xyz", "api.together.ai", "api.replicate.com", "openrouter.ai",
    "api.perplexity.ai", "api.deepseek.com", "api-inference.huggingface.co",
    "api.x.ai", "api.fireworks.ai",
})

LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "[::1]", "0.0.0.0"})

_URL_RE = re.compile(r"https?://([^\s\"'/:]+)(?::\d+)?")

FIRST_PARTY = frozenset({"spec", "gen", "score", "compile_naive", "cli", "tests", "bench"})

# Nondeterminism, by module root. `random.Random(seed)` is fine -- a seeded
# generator IS the contract; the module-level random.* functions share one
# process-wide unseeded RNG and are not.
BANNED_CALLS = {
    "time": ("time", "time_ns", "monotonic", "monotonic_ns", "perf_counter", "perf_counter_ns"),
    "datetime": ("now", "utcnow", "today", "fromtimestamp"),
    "date": ("today",),
    "secrets": ("*",),
    "uuid": ("uuid1", "uuid4"),
    "os": ("urandom",),
    "random": ("*",),  # except Random -- handled below
}
RANDOM_OK = ("Random",)

# Iteration order of a directory is not a contract. Sort it or the bytes wander.
UNSORTED_ITER = ("glob", "iglob", "rglob", "iterdir", "listdir", "scandir", "walk")

# Mirrors .github/CODEOWNERS. Keep the two in sync -- see the note in that file.
SENSITIVE = (
    "score/*", "gen/*", "spec/*",
    "corpora/*/answer_key*", "*/answer_key*", "answer_key*",
    ".github/*", "CODEOWNERS", ".github/CODEOWNERS", "docs/CODEOWNERS",
    "Makefile", "pyproject.toml",
)


def py_files(root: Path, dirs: tuple[str, ...]) -> list[Path]:
    out: list[Path] = []
    for d in dirs:
        p = root / d
        if p.is_dir():
            out.extend(sorted(p.rglob("*.py")))  # sorted: this file guards determinism
    return out


def imported_roots(tree: ast.AST) -> list[tuple[str, int]]:
    found: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                found.append((a.name.split(".")[0], node.lineno))
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # relative import: first-party by construction
                continue
            if node.module:
                found.append((node.module.split(".")[0], node.lineno))
    return found


def dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = dotted(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def parsed(root: Path, dirs: tuple[str, ...]):
    for f in py_files(root, dirs):
        rel = f.relative_to(root).as_posix()
        src = f.read_text(encoding="utf-8")
        yield rel, src, ast.parse(src, filename=rel)


# --------------------------------------------------------------------------
# no-judge -- the entire technical differentiator, as a check
# --------------------------------------------------------------------------


def check_no_judge(root: Path) -> list[str]:
    bad: list[str] = []
    for rel, src, tree in parsed(root, SCORING_PATH):
        for mod, line in imported_roots(tree):
            if rel == READER:
                continue  # the reader ANSWERS over local urllib; loopback-checked in purity
            if mod in MODEL_RUNTIMES:
                bad.append(
                    f"{rel}:{line}: imports `{mod}` -- a model runtime in the scoring path. "
                    f"Only {READER} may drive a model, and only to ANSWER, never to JUDGE."
                )
            if mod in ESCAPE_IMPORTS:
                bad.append(
                    f"{rel}:{line}: imports `{mod}` -- an escape hatch out of the scoring "
                    f"path (shell-out / FFI / dynamic-import / raw socket). Only {READER} may "
                    "reach a runtime, over stdlib urllib to loopback. This closes the "
                    "`subprocess.run(['curl', 'https://api.openai.com/...'])` evasion."
                )
        # Identifiers only: a docstring that SAYS "no LLM judge" is fine, a
        # function that IS one is not. tokenize gives us NAME tokens, so strings
        # and comments are out of scope by construction.
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type != tokenize.NAME:
                continue
            lowered = tok.string.lower()
            if any(syn in lowered for syn in JUDGE_SYNONYMS):
                bad.append(
                    f"{rel}:{tok.start[0]}: identifier `{tok.string}` in the scoring path. "
                    "No LLM judge in the scoring path. Ever, under any synonym. (CLAUDE.md; "
                    "docs/DECISIONS.md sec. The Ceiling. Judge-based scorers do not transfer: "
                    "AUROC 0.90 -> 0.53.)"
                )
        # Hosted-LLM URL literals: a curl-to-a-hosted-API string survives even when
        # the transport import is renamed or dynamically loaded, so scan the source
        # too. Every scoring-path file, reader included -- the reader ANSWERS from a
        # LOCAL model and never names a hosted host.
        for m in _URL_RE.finditer(src):
            host = m.group(1)
            if host in HOSTED_LLM_HOSTS:
                line = src.count("\n", 0, m.start()) + 1
                bad.append(
                    f"{rel}:{line}: hosted-LLM host `{host}` named in the scoring path. A "
                    "hosted model is not reproducible and is not permitted (SPEC.md sec. 5); "
                    "naming one to GRADE would be an LLM judge (CLAUDE.md)."
                )
    return bad


# --------------------------------------------------------------------------
# purity -- stdlib-only, and no network but localhost
# --------------------------------------------------------------------------


def check_purity(root: Path) -> list[str]:
    bad: list[str] = []
    stdlib = sys.stdlib_module_names
    for rel, src, tree in parsed(root, SCORING_PATH):
        for mod, line in imported_roots(tree):
            if mod not in stdlib and mod not in FIRST_PARTY:
                bad.append(
                    f"{rel}:{line}: third-party import `{mod}`. The scoring path is "
                    "stdlib-only: a dependency here is a dependency a stranger has to trust."
                )
            if mod in NETWORK_STDLIB and rel != READER:
                bad.append(
                    f"{rel}:{line}: `{mod}` can reach the network. No network in the "
                    f"scoring path (SPEC.md sec. 5). Only {READER} may open a socket, and only "
                    "to the local reader."
                )

        # URL literals. The reader (READER) ANSWERS from a LOCAL model, so it is
        # held to loopback-only. EVERY OTHER scoring-path file must not name a
        # hosted-LLM API at all -- this is the second half of catching a
        # curl-to-api.openai.com smuggled into, say, score/grade.py, and it fires
        # even when the transport import was renamed or dynamically loaded.
        for m in _URL_RE.finditer(src):
            host = m.group(1)
            line = src.count("\n", 0, m.start()) + 1
            if rel == READER:
                if host not in LOCAL_HOSTS:
                    bad.append(
                        f"{READER}:{line}: URL host `{host}` is not local. The frozen reader is "
                        "LOCAL open-weights pinned by hash. A hosted API is not reproducible and "
                        "is not permitted in the scoring path (SPEC.md sec. 5)."
                    )
            elif host in HOSTED_LLM_HOSTS:
                bad.append(
                    f"{rel}:{line}: hosted-LLM host `{host}` in the scoring path. A hosted API "
                    "is not reproducible and is not permitted (SPEC.md sec. 5); only "
                    f"{READER} may reach a runtime, and only the LOCAL one on loopback."
                )
    return bad


# --------------------------------------------------------------------------
# determinism -- score = f(bundle, corpus, seed, bench_version), bit-identical
# --------------------------------------------------------------------------


def _within_sorted(node: ast.AST, parents: dict[ast.AST, ast.AST]) -> bool:
    """True iff `node` is lexically inside a `sorted(...)` call. Walks the parent
    chain rather than checking only the immediate parent, so a walk wrapped through
    a generator expression -- `sorted(f for f in root.rglob('*'))`, exactly what
    spec/okf.py does -- is recognised as sorted and not falsely flagged. A sibling
    `sorted(...)` in another statement is NOT an ancestor, so genuine unsorted
    iteration is still caught."""
    cur = parents.get(node)
    while cur is not None:
        if isinstance(cur, ast.Call) and isinstance(cur.func, ast.Name) and cur.func.id == "sorted":
            return True
        cur = parents.get(cur)
    return False


def check_determinism(root: Path) -> list[str]:
    bad: list[str] = []
    # Full SCORING_PATH, not just ("gen", "score"): spec/ owns tokens.py (the
    # fidelity DENOMINATOR) and okf.py (the bundle walk), both of which feed the
    # score, so a clock or an unsorted walk there wanders the bytes just the same
    # (SPEC.md sec. 5). SCORING_PATH == ("spec", "score", "gen").
    for rel, _src, tree in parsed(root, SCORING_PATH):
        parents: dict[ast.AST, ast.AST] = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                parents[child] = node

        # `from random import choice` then bare choice(...): same crime, no dot.
        bare: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module in BANNED_CALLS and not node.level:
                for a in node.names:
                    if node.module == "random" and a.name in RANDOM_OK:
                        continue
                    bare[a.asname or a.name] = node.module

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = dotted(node.func)
            if not name:
                continue
            parts = name.split(".")
            leaf = parts[-1]

            if isinstance(node.func, ast.Name) and name in bare:
                bad.append(
                    f"{rel}:{node.lineno}: `{name}` (from {bare[name]}) is a clock or an "
                    "unseeded RNG."
                )
                continue

            for mod, banned in BANNED_CALLS.items():
                if mod not in parts[:-1]:
                    continue
                if mod == "random" and leaf in RANDOM_OK:
                    continue
                if leaf in banned or banned == ("*",):
                    bad.append(
                        f"{rel}:{node.lineno}: `{name}` -- a clock or an unseeded RNG in the "
                        "scoring path. Seed every RNG explicitly from the seed argument "
                        "(random.Random(seed)); score = f(bundle, corpus, seed, bench_version)."
                    )
                    break

            if leaf in UNSORTED_ITER and not _within_sorted(node, parents):
                bad.append(
                    f"{rel}:{node.lineno}: `{name}(...)` is not wrapped in sorted(). "
                    "Directory order is not a contract; the bytes must be. Write "
                    f"sorted({leaf}(...))."
                )
    return bad


# --------------------------------------------------------------------------
# sensitive -- a non-maintainer may not touch the scorer (MINING.md)
# --------------------------------------------------------------------------


def check_sensitive(author: str, changed: list[str]) -> list[str]:
    if author in MAINTAINERS:
        return []
    hits: list[str] = []
    for path in sorted(changed):
        for pat in SENSITIVE:
            if fnmatch(path, pat) or (pat.endswith("/*") and path.startswith(pat[:-1])):
                hits.append(
                    f"{path}: matches maintainer-only `{pat}`. A change here by a "
                    "non-maintainer must never merge or be trusted by the evaluator "
                    "(.github/CODEOWNERS; docs/MINING.md). A contributor edit to the scorer "
                    "can never be trusted by the scorer."
                )
                break
    return hits


CHECKS = {
    "no-judge": check_no_judge,
    "purity": check_purity,
    "determinism": check_determinism,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checks", nargs="*", default=["all"],
                    choices=["all", "sensitive", *CHECKS], metavar="CHECK")
    ap.add_argument("--root", default=".", type=Path)
    ap.add_argument("--author", default="", help="PR author login (sensitive)")
    ap.add_argument("--changed", type=Path, help="file of changed paths, one per line (sensitive)")
    args = ap.parse_args(argv)

    names = args.checks or ["all"]
    if "all" in names:
        names = list(CHECKS)

    failures: list[str] = []
    for name in names:
        if name == "sensitive":
            if args.changed is None:
                ap.error("sensitive needs --changed")
            paths = [p.strip() for p in args.changed.read_text().splitlines() if p.strip()]
            found = check_sensitive(args.author, paths)
            if args.author in MAINTAINERS:
                print(f"sensitive   OK  ({args.author} is a maintainer; {len(paths)} paths)")
                continue
        else:
            found = CHECKS[name](args.root.resolve())

        if found:
            print(f"{name:<11} FAIL")
            for f in found:
                print(f"  {f}")
            failures.extend(found)
        else:
            print(f"{name:<11} OK")

    if failures:
        print(f"\n{len(failures)} violation(s). This is a house rule, not a style "
              "preference -- see CLAUDE.md. It does not merge.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
