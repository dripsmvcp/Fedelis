"""The frozen reader -- docs/SPEC.md §3 step 3.

A pinned local open-weights model, T=0, greedy, answering held-out questions
while seeing ONLY the verified bundle. Never the corpus. Never the internet.

Three constraints are load-bearing and invisible from the call site:

  * The reader is LOCAL (ollama on loopback). A hosted API is not reproducible:
    its weights change under you and the determinism contract collapses
    (docs/WEEK-1.md, Traps). `_assert_local` enforces this rather than trusting
    the caller to remember it.

  * The reader is PINNED BY DIGEST, and a mismatch RAISES. A reader that
    silently changes under you is exactly the failure the determinism contract
    exists to prevent, and it is undetectable after the fact -- the scores just
    move.

  * The reader ANSWERS. It never JUDGES. Grading is mechanical string matching
    in score/grade.py. There is no model in the scoring path that exercises
    judgement, and there never will be (CLAUDE.md, house rules).

Talks HTTP with stdlib urllib only. A dependency in the scoring path is a
dependency a stranger has to trust.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

DEFAULT_HOST = "http://localhost:11434"

# A cold model load on CPU is slow. It is still local, so waiting is free of
# everything except patience; timing out mid-corpus would poison a whole run.
DEFAULT_TIMEOUT = 600.0

# The reply that means "the context does not contain this". It is load-bearing:
# it is how a fact the compiler silently DROPPED shows up as a LOSS rather than
# as a lucky guess from the reader's own weights. Without it we would be
# measuring the reader's pretraining, not the compiler's fidelity.
UNKNOWN = "UNKNOWN"

# Greedy decoding. Every key here is part of `score = f(bundle, corpus, seed,
# bench_version)`:
#   temperature 0 + top_k 1  -> argmax decoding, no sampling
#   top_p 1                  -> nucleus never truncates the (already argmax) tail
#   seed 0                   -> pins the RNG the sampler still consults
#   num_predict              -> short answers only; grading is exact-match/token-F1
#   num_ctx                  -> MUST be >= the context budget being scored. ollama
#                               SILENTLY truncates a prompt longer than num_ctx, and
#                               a truncated context measures the runtime, not the
#                               compiler. Callers scoring the 16k/64k rows of the
#                               fidelity curve must raise this.
GREEDY_OPTIONS: dict[str, Any] = {
    "temperature": 0,
    "seed": 0,
    "top_k": 1,
    "top_p": 1,
    "num_predict": 64,
    "num_ctx": 8192,
}

# Sampling keys that may not be overridden into a non-greedy value. num_predict
# and num_ctx are budget knobs, not sampling knobs, and are free to move.
_GREEDY_INVARIANTS: dict[str, Any] = {"temperature": 0, "top_k": 1, "top_p": 1}

# The prompt is part of the scoring contract, not a tuning surface. Editing it
# moves every score ever published; it rotates with BENCH_VERSION.
SYSTEM_PROMPT = (
    "You answer questions from a CONTEXT.\n"
    "\n"
    "Rules:\n"
    "1. Use ONLY the CONTEXT. Ignore anything you know from outside it.\n"
    "2. Answer with the shortest exact span that answers the question: a name, a "
    "number, a date, a short phrase. No sentence, no explanation, no restatement "
    "of the question.\n"
    "3. If the CONTEXT does not state the answer, reply with exactly: UNKNOWN\n"
    "\n"
    "Never guess."
)

USER_TEMPLATE = "CONTEXT:\n{context}\n\nQUESTION: {question}\nANSWER:"

_HEX64 = re.compile(r"\A[0-9a-f]{64}\Z")
# qwen3 / deepseek-r1 emit reasoning traces. We ask the runtime not to (think:
# false), but a model that inlines them anyway must still be handled, and it must
# be handled DETERMINISTICALLY -- a regex, not a heuristic.
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)
_BLOB_DIGEST = re.compile(r"blobs[/\\]sha256[-:]([0-9a-f]{64})", re.IGNORECASE)
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "[::1]", "0.0.0.0"})


class ReaderError(RuntimeError):
    """The local reader could not be reached or did not answer."""


class ModelNotFound(ReaderError):
    """The runtime does not serve the requested model."""


class DigestMismatch(ReaderError):
    """The SERVED model is not the model the spec pinned."""


class NonLocalReader(ReaderError):
    """A reader was pointed at something other than loopback."""


# --------------------------------------------------------------------------
# HTTP -- stdlib urllib, loopback only
# --------------------------------------------------------------------------


def _assert_local(host: str) -> None:
    parsed = urllib.parse.urlsplit(host)
    if parsed.scheme not in ("http", "https"):
        raise NonLocalReader(f"reader host must be http(s): {host!r}")
    if (parsed.hostname or "") not in _LOCAL_HOSTS:
        # SPEC.md §5: no network in the scoring path. The pinned local reader on
        # loopback is the single exception, and it is checked, not assumed.
        raise NonLocalReader(
            f"reader host must be loopback, got {host!r}. A hosted or remote model "
            "is not reproducible and is not permitted in the scoring path."
        )


def _request(url: str, payload: dict[str, Any] | None, timeout: float) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="GET" if data is None else "POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace").strip()
        raise ReaderError(f"{url} -> HTTP {e.code}: {detail}") from e
    except urllib.error.URLError as e:
        raise ReaderError(f"cannot reach local reader at {url}: {e.reason}") from e
    try:
        parsed = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ReaderError(f"{url} returned non-JSON: {body[:200]!r}") from e
    if not isinstance(parsed, dict):
        raise ReaderError(f"{url} returned {type(parsed).__name__}, expected object")
    return parsed


# --------------------------------------------------------------------------
# The pin
# --------------------------------------------------------------------------


def _normalize_digest(digest: str) -> str:
    d = digest.strip().lower()
    for prefix in ("sha256:", "sha256-"):
        if d.startswith(prefix):
            d = d[len(prefix) :]
    return d


def _normalize_model(model: str) -> str:
    # ollama resolves a bare name to :latest. Do it here so the tag we compare
    # against /api/tags is the tag that will actually be served.
    m = model.strip()
    return m if ":" in m else f"{m}:latest"


def resolve_digest(model: str, host: str = DEFAULT_HOST, timeout: float = DEFAULT_TIMEOUT) -> str:
    """The digest of the model the runtime is ACTUALLY serving, as bare lowercase
    hex (no `sha256:` prefix).

    /api/tags carries the manifest digest, which covers weights AND the chat
    template AND the baked-in parameters -- all three change the output, so all
    three must be inside the pin. That is the digest we want.

    /api/show does not report it, so the fallback parses the weights-blob digest
    out of the modelfile. NOTE: those are two different digest namespaces. A spec
    pinned from one will not compare equal to the other, and OllamaReader will
    refuse to run. That is the correct direction to fail.
    """
    _assert_local(host)
    want = _normalize_model(model)
    tags = _request(f"{host.rstrip('/')}/api/tags", None, timeout)
    entries = tags.get("models")
    if isinstance(entries, list):
        # Sorted: /api/tags order is the server's, and nothing that feeds a score
        # may depend on somebody else's iteration order.
        for entry in sorted(
            (e for e in entries if isinstance(e, dict)),
            key=lambda e: str(e.get("name", "")),
        ):
            names = {_normalize_model(str(entry.get(k, ""))) for k in ("name", "model") if entry.get(k)}
            if want in names:
                digest = _normalize_digest(str(entry.get("digest", "")))
                if _HEX64.match(digest):
                    return digest
                break

    show = _request(f"{host.rstrip('/')}/api/show", {"model": want}, timeout)
    found = _BLOB_DIGEST.search(str(show.get("modelfile", "")))
    if found:
        return found.group(1).lower()
    raise ModelNotFound(f"local runtime serves no digest for model {want!r}")


# --------------------------------------------------------------------------
# The reader
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ReaderSpec:
    """The pin. Goes into RESULT_JSON verbatim: a score is meaningless without
    the identity of the reader that produced it."""

    model: str
    digest: str
    options: dict[str, Any] = field(default_factory=lambda: dict(GREEDY_OPTIONS))

    def __post_init__(self) -> None:
        if not _HEX64.match(_normalize_digest(self.digest)):
            # An empty or malformed digest is an UNPINNED reader. There is no
            # convenience worth that hole; call resolve_digest() and record it.
            raise ValueError(
                f"ReaderSpec.digest must be a sha256 hex digest, got {self.digest!r}. "
                "Use resolve_digest(model) and commit the result."
            )
        for key, required in _GREEDY_INVARIANTS.items():
            if key in self.options and self.options[key] != required:
                raise ValueError(
                    f"ReaderSpec.options[{key!r}] = {self.options[key]!r} is not greedy "
                    f"(must be {required!r}). Sampling breaks bit-identical re-runs."
                )
        if "seed" in self.options and not isinstance(self.options["seed"], int):
            raise ValueError("ReaderSpec.options['seed'] must be an int")

    def resolved_options(self) -> dict[str, Any]:
        """Greedy defaults, overridden by the spec's budget knobs. Sorted, because
        this dict is serialised into the request body and into the report."""
        merged = dict(GREEDY_OPTIONS)
        merged.update(self.options)
        return {k: merged[k] for k in sorted(merged)}


@runtime_checkable
class Reader(Protocol):
    def answer(self, context: str, question: str) -> str: ...


def strip_reasoning(text: str) -> str:
    """Remove reasoning traces, deterministically.

    An UNCLOSED <think> means num_predict cut the model off mid-thought: there is
    no answer in there, and the honest report of that is UNKNOWN -- the same thing
    a dropped fact produces. We do not case-fold, depunctuate or reflow; that is
    score/grade.py's job, and doing it twice in two places is how the two quietly
    disagree.
    """
    out = _THINK_BLOCK.sub("", text)
    out = _THINK_OPEN.sub("", out)
    out = out.strip()
    return out if out else UNKNOWN


class OllamaReader:
    """Frozen reader backed by a local ollama runtime.

    Verifies at construction that the SERVED digest is the pinned digest, and
    raises on mismatch.
    """

    def __init__(
        self,
        spec: ReaderSpec,
        host: str = DEFAULT_HOST,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        _assert_local(host)
        self.spec = spec
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.model = _normalize_model(spec.model)
        self.options = spec.resolved_options()
        # Not part of the pin; `think` is a top-level request field in ollama, not
        # an option. Default false: a reader that thinks burns num_predict on tokens
        # nobody grades.
        self.think = bool(self.options.pop("think", False))
        # Telemetry only. Never read by the scoring path -- it is the prompt token
        # count of the LAST call, and score/report.py counts context tokens itself.
        self.last_prompt_eval_count: int | None = None

        served = resolve_digest(self.model, self.host, self.timeout)
        pinned = _normalize_digest(spec.digest)
        if served != pinned:
            raise DigestMismatch(
                f"frozen reader {self.model!r} is not frozen: pinned "
                f"sha256:{pinned}, served sha256:{served}. Re-pin deliberately or "
                "re-pull the model; do not score across a reader change."
            )

    def request_body(self, context: str, question: str) -> dict[str, Any]:
        return {
            "model": self.model,
            "stream": False,
            "think": self.think,
            "options": dict(self.options),
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_TEMPLATE.format(context=context, question=question)},
            ],
        }

    def answer(self, context: str, question: str) -> str:
        resp = _request(f"{self.host}/api/chat", self.request_body(context, question), self.timeout)
        message = resp.get("message")
        if not isinstance(message, dict):
            raise ReaderError(f"reader returned no message: {resp!r}")
        count = resp.get("prompt_eval_count")
        self.last_prompt_eval_count = count if isinstance(count, int) else None
        # `message.thinking` (when the runtime separates it) is dropped on the
        # floor: it is not an answer and it is not graded.
        return strip_reasoning(str(message.get("content", "")))


def load_reader(spec: ReaderSpec, host: str = DEFAULT_HOST, timeout: float = DEFAULT_TIMEOUT) -> Reader:
    """Construct the pinned reader. Raises if the served model is not the pinned
    model, before a single question is asked."""
    return OllamaReader(spec, host=host, timeout=timeout)


# --------------------------------------------------------------------------
# Asking
# --------------------------------------------------------------------------


def _question_fields(q: Any) -> tuple[str, str]:
    """Accepts spec.types.Question, a mapping, or a (qid, text) pair. read.py does
    not import spec/ -- the reader needs two strings, not a data model."""
    qid = getattr(q, "qid", None)
    text = getattr(q, "text", None)
    if qid is not None and text is not None:
        return str(qid), str(text)
    if isinstance(q, dict):
        return str(q["qid"]), str(q["text"])
    if isinstance(q, (tuple, list)) and len(q) == 2:
        return str(q[0]), str(q[1])
    raise TypeError(f"cannot read qid/text from {q!r}")


def answer_questions(reader: Reader, context: str, questions: Sequence[Any]) -> dict[str, str]:
    """{qid: answer} for every question, in the order given.

    Order is the caller's sequence order, preserved -- so pass an ordered
    sequence. A set would make the output depend on hash randomisation, which is
    the exact class of bug the determinism contract forbids; passing one raises.
    """
    if not isinstance(questions, Sequence) or isinstance(questions, (str, bytes)):
        raise TypeError(
            f"questions must be an ordered sequence, got {type(questions).__name__}. "
            "Unordered input makes the output order non-deterministic."
        )
    answers: dict[str, str] = {}
    for q in questions:
        qid, text = _question_fields(q)
        if qid in answers:
            raise ValueError(f"duplicate qid {qid!r}: an answer would be silently overwritten")
        answers[qid] = reader.answer(context, text)
    return answers
