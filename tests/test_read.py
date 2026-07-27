"""The frozen reader must be frozen, greedy, local, and mechanical.

No test here requires a live ollama: the HTTP layer is mocked, because CI has no
GPU, no model pull, and no patience. The one live test is gated behind
FIDELIS_LIVE_OLLAMA=1.
"""

from __future__ import annotations

import io
import json
import os
import urllib.error
import urllib.request

import pytest

from score import read
from score.read import (
    UNKNOWN,
    DigestMismatch,
    ModelNotFound,
    NonLocalReader,
    OllamaReader,
    Reader,
    ReaderError,
    ReaderSpec,
    answer_questions,
    load_reader,
    resolve_digest,
    strip_reasoning,
)

DIGEST = "8f68893c685c3ddff2aa3fffce2aa60a30bb2da65ca488b61fff134a4d1730e7"
OTHER_DIGEST = "2a654d98e6fba55d452b7043684e9b57a947e393bbffa62485a7aac05ee4eefd"
BLOB_DIGEST = "3d0b790534fe4b79525fc3692950408dca41171676ed7e21db57af5c65ef6ab6"

TAGS = {
    "models": [
        {"name": "qwen3:1.7b", "model": "qwen3:1.7b", "digest": DIGEST},
        {"name": "qwen3.5:4b", "model": "qwen3.5:4b", "digest": OTHER_DIGEST},
        {"name": "smollm2:latest", "model": "smollm2:latest", "digest": "a" * 64},
    ]
}


class FakeResponse(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class FakeOllama:
    """Records every request body, so a test can assert on what the reader really
    sent -- not on what we hope it sent."""

    def __init__(self, content: str = "42 percent", tags: dict | None = None):
        self.content = content
        self.tags = TAGS if tags is None else tags
        self.calls: list[tuple[str, dict | None]] = []
        self.chat_bodies: list[dict] = []

    def __call__(self, req, timeout=None):
        url = req.full_url
        payload = json.loads(req.data.decode()) if req.data else None
        self.calls.append((url, payload))
        if url.endswith("/api/tags"):
            return FakeResponse(json.dumps(self.tags).encode())
        if url.endswith("/api/show"):
            model = (payload or {}).get("model", "")
            known = {m.get("name") for m in self.tags.get("models", [])}
            if model not in known:
                raise urllib.error.HTTPError(
                    url, 404, "Not Found", {}, io.BytesIO(b'{"error":"model not found"}')
                )
            modelfile = f"FROM /root/.ollama/models/blobs/sha256-{BLOB_DIGEST}\n"
            return FakeResponse(json.dumps({"modelfile": modelfile}).encode())
        if url.endswith("/api/chat"):
            self.chat_bodies.append(payload)
            return FakeResponse(
                json.dumps(
                    {
                        "model": payload["model"],
                        "message": {"role": "assistant", "content": self.content},
                        "done": True,
                        "prompt_eval_count": 123,
                    }
                ).encode()
            )
        raise AssertionError(f"unexpected url {url}")


@pytest.fixture
def ollama(monkeypatch):
    fake = FakeOllama()
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    return fake


def spec(digest: str = DIGEST, **options) -> ReaderSpec:
    return ReaderSpec(model="qwen3:1.7b", digest=digest, options=dict(options))


# --------------------------------------------------------------------------
# The pin
# --------------------------------------------------------------------------


def test_resolve_digest_reads_the_manifest_digest(ollama):
    assert resolve_digest("qwen3:1.7b") == DIGEST


def test_resolve_digest_resolves_a_bare_name_to_latest(ollama):
    assert resolve_digest("smollm2") == "a" * 64


def test_resolve_digest_falls_back_to_show_when_tags_has_no_digest(monkeypatch):
    fake = FakeOllama(tags={"models": [{"name": "qwen3:1.7b", "model": "qwen3:1.7b"}]})
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    # Weights-blob digest, a different namespace from the manifest digest -- which
    # is why a spec pinned from /api/tags will (correctly) refuse to run here.
    assert resolve_digest("qwen3:1.7b") == BLOB_DIGEST


def test_resolve_digest_unknown_model_raises(ollama):
    with pytest.raises(ReaderError):
        resolve_digest("llama9:400b")


def test_digest_mismatch_raises_at_construction(ollama):
    # The whole point: an unpinned reader that silently changes under you is
    # undetectable after the fact -- the scores just move.
    with pytest.raises(DigestMismatch) as e:
        load_reader(spec(digest=OTHER_DIGEST))
    assert "not frozen" in str(e.value)
    assert not ollama.chat_bodies  # it refused BEFORE asking a single question


def test_digest_match_constructs(ollama):
    reader = load_reader(spec())
    assert isinstance(reader, OllamaReader)
    assert isinstance(reader, Reader)


def test_digest_accepts_prefixed_and_uppercase_forms(ollama):
    load_reader(spec(digest=f"sha256:{DIGEST.upper()}"))


def test_reader_spec_rejects_an_unpinned_digest():
    for bad in ("", "latest", "sha256:", "deadbeef"):
        with pytest.raises(ValueError):
            ReaderSpec(model="qwen3:1.7b", digest=bad)


def test_reader_spec_rejects_non_greedy_options():
    for bad in ({"temperature": 0.7}, {"top_k": 40}, {"top_p": 0.9}, {"seed": "x"}):
        with pytest.raises(ValueError):
            ReaderSpec(model="qwen3:1.7b", digest=DIGEST, options=bad)


def test_reader_spec_allows_budget_knobs():
    s = ReaderSpec(model="qwen3:1.7b", digest=DIGEST, options={"num_ctx": 65536})
    assert s.resolved_options()["num_ctx"] == 65536
    assert s.resolved_options()["temperature"] == 0


# --------------------------------------------------------------------------
# Locality -- SPEC.md §5, no network in the scoring path
# --------------------------------------------------------------------------


@pytest.mark.parametrize("host", ["http://ollama.example.com:11434", "https://api.openai.com"])
def test_a_remote_reader_is_refused(host, ollama):
    with pytest.raises(NonLocalReader):
        load_reader(spec(), host=host)
    with pytest.raises(NonLocalReader):
        resolve_digest("qwen3:1.7b", host=host)
    assert not ollama.calls  # refused before a packet left the box


def test_loopback_is_allowed(ollama):
    load_reader(spec(), host="http://127.0.0.1:11434")


# --------------------------------------------------------------------------
# The request really is greedy
# --------------------------------------------------------------------------


def test_request_body_is_greedy(ollama):
    reader = load_reader(spec())
    reader.answer("The fee is 42 percent.", "What is the fee?")

    (body,) = ollama.chat_bodies
    assert body["model"] == "qwen3:1.7b"
    assert body["stream"] is False
    assert body["think"] is False  # thinking burns num_predict on ungraded tokens
    opts = body["options"]
    assert opts["temperature"] == 0
    assert opts["seed"] == 0
    assert opts["top_k"] == 1
    assert opts["top_p"] == 1
    assert opts["num_predict"] > 0
    assert "think" not in opts  # think is a top-level field, not a sampling option
    assert "num_ctx" in opts  # ollama silently truncates past num_ctx


def test_request_carries_only_the_context(ollama):
    reader = load_reader(spec())
    reader.answer("BUNDLE TEXT", "What is the fee?")

    (body,) = ollama.chat_bodies
    system, user = body["messages"]
    assert system["role"] == "system"
    assert UNKNOWN in system["content"]  # the escape hatch that turns a drop into a loss
    assert "ONLY the CONTEXT" in system["content"]
    assert "BUNDLE TEXT" in user["content"]
    assert "What is the fee?" in user["content"]


def test_budget_knob_reaches_the_request(ollama):
    reader = load_reader(spec(num_ctx=16384, num_predict=32))
    reader.answer("ctx", "q")
    opts = ollama.chat_bodies[0]["options"]
    assert opts["num_ctx"] == 16384
    assert opts["num_predict"] == 32
    assert opts["temperature"] == 0


# --------------------------------------------------------------------------
# Reasoning traces
# --------------------------------------------------------------------------


def test_think_block_is_stripped():
    assert strip_reasoning("<think>the user wants the fee</think>42 percent") == "42 percent"
    assert strip_reasoning("<think>\nhm\n</think>\n\n42 percent\n") == "42 percent"
    assert strip_reasoning("<THINK>x</THINK> 42") == "42"


def test_an_unclosed_think_block_is_a_truncated_thought_not_an_answer():
    # num_predict cut the model off mid-thought. There is no answer in there, and
    # the honest report of that is UNKNOWN -- the same signal a dropped fact gives.
    assert strip_reasoning("<think>let me look for the fee in the con") == UNKNOWN


def test_an_empty_answer_becomes_unknown():
    assert strip_reasoning("") == UNKNOWN
    assert strip_reasoning("   \n ") == UNKNOWN


def test_unknown_passes_through_untouched(monkeypatch):
    fake = FakeOllama(content="UNKNOWN")
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    assert load_reader(spec()).answer("nothing relevant", "What is the fee?") == UNKNOWN


def test_reader_strips_think_from_a_live_response(monkeypatch):
    fake = FakeOllama(content="<think>The context says 42.</think>\n42 percent")
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    assert load_reader(spec()).answer("The fee is 42 percent.", "Fee?") == "42 percent"


def test_reader_does_not_normalise_the_answer(monkeypatch):
    # Case, punctuation and spacing belong to score/grade.py. Normalising in two
    # places is how the two quietly disagree.
    fake = FakeOllama(content="  Forty-Two Percent.  ")
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    assert load_reader(spec()).answer("c", "q") == "Forty-Two Percent."


# --------------------------------------------------------------------------
# answer_questions
# --------------------------------------------------------------------------


class ScriptedReader:
    """Answers with the question text, so order and coverage are observable."""

    def __init__(self):
        self.seen: list[str] = []

    def answer(self, context: str, question: str) -> str:
        self.seen.append(question)
        return f"a:{question}"


def test_answer_questions_returns_one_entry_per_question_in_order():
    from spec.types import Question

    questions = [
        Question(qid=f"q{i}", text=f"question {i}?", gold=("x",), fact_id=f"f{i}")
        for i in (3, 1, 2)
    ]
    reader = ScriptedReader()
    answers = answer_questions(reader, "CTX", questions)

    assert list(answers) == ["q3", "q1", "q2"]  # caller's order, preserved
    assert answers == {"q3": "a:question 3?", "q1": "a:question 1?", "q2": "a:question 2?"}
    assert reader.seen == ["question 3?", "question 1?", "question 2?"]


def test_answer_questions_is_deterministic_across_runs(ollama):
    from spec.types import Question

    questions = [Question(qid=f"q{i}", text=f"q{i}?", gold=("x",), fact_id=f"f{i}") for i in range(5)]
    reader = load_reader(spec())
    first = answer_questions(reader, "CTX", questions)
    second = answer_questions(reader, "CTX", questions)
    assert first == second
    assert list(first) == list(second)
    assert len(first) == 5


def test_answer_questions_accepts_dicts_and_pairs():
    reader = ScriptedReader()
    assert answer_questions(reader, "CTX", [{"qid": "q1", "text": "t1"}]) == {"q1": "a:t1"}
    assert answer_questions(reader, "CTX", [("q2", "t2")]) == {"q2": "a:t2"}


def test_answer_questions_rejects_duplicate_qids():
    with pytest.raises(ValueError):
        answer_questions(ScriptedReader(), "CTX", [("q1", "a"), ("q1", "b")])


def test_answer_questions_rejects_unordered_input():
    # A set would make the output order depend on hash randomisation.
    with pytest.raises(TypeError):
        answer_questions(ScriptedReader(), "CTX", {("q1", "a"), ("q2", "b")})


def test_answer_questions_passes_the_same_context_to_every_question(ollama):
    reader = load_reader(spec())
    answer_questions(reader, "THE BUNDLE", [("q1", "one?"), ("q2", "two?")])
    contexts = {b["messages"][1]["content"].split("\n\nQUESTION:")[0] for b in ollama.chat_bodies}
    assert contexts == {"CONTEXT:\nTHE BUNDLE"}


# --------------------------------------------------------------------------
# Transport failures are loud
# --------------------------------------------------------------------------


def test_unreachable_runtime_raises(monkeypatch):
    def dead(req, timeout=None):
        raise urllib.error.URLError("Connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", dead)
    with pytest.raises(ReaderError):
        resolve_digest("qwen3:1.7b")


def test_missing_message_raises(monkeypatch):
    class NoMessage(FakeOllama):
        def __call__(self, req, timeout=None):
            if req.full_url.endswith("/api/chat"):
                return FakeResponse(json.dumps({"done": True}).encode())
            return super().__call__(req, timeout)

    monkeypatch.setattr(urllib.request, "urlopen", NoMessage())
    with pytest.raises(ReaderError):
        load_reader(spec()).answer("c", "q")


# --------------------------------------------------------------------------
# Live -- opt-in, never in CI
# --------------------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("FIDELIS_LIVE_OLLAMA") != "1",
    reason="set FIDELIS_LIVE_OLLAMA=1 to run against a local ollama",
)
def test_live_reader_answers_from_context_and_says_unknown_otherwise():
    model = os.environ.get("FIDELIS_READER_MODEL", "qwen3:1.7b")
    reader = load_reader(ReaderSpec(model=model, digest=resolve_digest(model)))

    ctx = "The SN74 emission share for sparkinfer is 32 percent."
    assert "32" in reader.answer(ctx, "What is sparkinfer's emission share?")
    # The control that makes a DROPPED fact legible as a loss instead of a guess.
    assert reader.answer(ctx, "What is the capital of France?") == UNKNOWN

    # Greedy means greedy: same prompt, same bytes.
    a = reader.answer(ctx, "What is sparkinfer's emission share?")
    b = reader.answer(ctx, "What is sparkinfer's emission share?")
    assert a == b
