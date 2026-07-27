"""The quotes are the payload.

A receipt is verified with `raw[start:end] == quote.encode("utf-8")` and nothing
else (SPEC.md §1). So the only interesting question about the bundle format is
whether a quote survives a write/read cycle byte for byte. Most of this file is
that question, asked in the nastiest way available.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import types as pytypes
from pathlib import Path

import pytest

from spec import frontmatter, okf
from spec.okf import Page
from spec.tokens import count_tokens
from spec.types import Claim, Receipt, source_id

# Everything that has ever broken a YAML round-trip, in one string: the frontmatter
# delimiter, a sequence marker, a mapping colon, a comment marker, both quote
# styles, a backslash, control characters, tab, CR/CRLF, the YAML-1.1 line breaks
# (NEL/LS/PS), a BOM, leading and trailing whitespace, an astral emoji, combining
# marks, and a block-scalar indicator.
NASTY = (
    "  leading and trailing  \n"
    "---\n"
    "- item: value # not a comment\n"
    "key: value\ttabbed\r\n"
    'he said "hi" and \'bye\' and C:\\path\\to\\x\n'
    "# hash\n"
    "| block > folded\n"
    "\x00nul \x7fdel \x1besc\n"
    "\x85nel  ls  ps ﻿bom\n"
    "unicode: ü ́combining \U0001f40d 中文\n"
    "trailing spaces   "
)


def _corpus_doc() -> tuple[bytes, int, int, str]:
    """A source document with NASTY embedded, plus the byte span it occupies.
    This is exactly what a receipt points at."""
    prefix = "intro \U0001f40d paragraph\n\n"
    suffix = "\n\nafterwards"
    raw = (prefix + NASTY + suffix).encode("utf-8")
    start = len(prefix.encode("utf-8"))
    end = start + len(NASTY.encode("utf-8"))
    assert raw[start:end].decode("utf-8") == NASTY
    return raw, start, end, source_id(raw)


def _nasty_claim() -> tuple[Claim, bytes]:
    raw, start, end, src = _corpus_doc()
    claim = Claim(
        id="c-nasty",
        text="The source contains a hostile span.",
        receipts=(Receipt(source=src, start=start, end=end, quote=NASTY),),
    )
    return claim, raw


# --------------------------------------------------------------------------
# frontmatter: the escape is the whole ballgame
# --------------------------------------------------------------------------


def test_nasty_string_round_trips_byte_identically():
    obj = {"quote": NASTY}
    text = frontmatter.dump(obj)
    assert frontmatter.parse(text)["quote"] == NASTY
    # A lossy escape would still round-trip if the loss were symmetric, so also
    # pin the loss to zero at the byte level against the original.
    assert frontmatter.parse(text)["quote"].encode("utf-8") == NASTY.encode("utf-8")


def test_dump_is_idempotent_and_single_line():
    obj = {"quote": NASTY}
    once = frontmatter.dump(obj)
    twice = frontmatter.dump(frontmatter.parse(once))
    assert once == twice
    # One physical line means no folding, which is why leading/trailing spaces
    # and CR survive at all.
    assert len(once.rstrip("\n").split("\n")) == 1


@pytest.mark.parametrize(
    "value",
    [
        "",
        " ",
        "   leading",
        "trailing   ",
        "\n",
        "\r\n",
        "a:b",
        "a: b",
        "a # b",
        "#leading-hash",
        "- dash",
        "| pipe",
        "> gt",
        "&anchor",
        "*alias",
        "!tag",
        "{flow}",
        "[flow]",
        "%directive",
        "@reserved",
        "`backtick",
        "yes",
        "no",
        "null",
        "true",
        "~",
        "007",
        "1.5",
        "2026-07-14",
        "12:30",
        "0x1f",
        '"quoted"',
        "'single'",
        "back\\slash",
        "\\u0041 not an escape",
        "\U0001f40d",
        "\x00\x7f\x1b\x85  ﻿",
        "line1\nline2\r\nline3",
        "tab\tsep",
        # BMP non-characters. These look ordinary, can appear in a real source, and
        # fall OUTSIDE YAML's c-printable [#xE000-#xFFFD] -- emitted raw they do not
        # merely round-trip badly, they make the document unparseable.
        "￾",
        "￿",
        "﷐",       # non-character but c-printable: must NOT be over-escaped
        "\U0001fffe",   # astral non-character: c-printable, stays raw
    ],
)
def test_every_hostile_scalar_round_trips(value):
    text = frontmatter.dump({"quote": value})
    assert frontmatter.parse(text)["quote"] == value


def test_lone_surrogate_is_refused_rather_than_mangled():
    # Not encodable as UTF-8, so it is not a span of any real source. Silently
    # escaping it would round-trip asymmetrically.
    with pytest.raises(frontmatter.FrontmatterError):
        frontmatter.dump({"quote": "\ud83d"})


def test_fuzz_quotes_round_trip_and_stay_valid_yaml():
    """The escaper is the highest-risk code in the repo: a lossy escape breaks every
    receipt at once, and it breaks them silently. Seeded, so it is deterministic."""
    yaml = pytest.importorskip("yaml")
    rng = random.Random(20260714)
    alphabet = list("\"'\\:#-|>&*!%@`,?[]{}\n\r\t \x00\x1b\x7f\x85\xa0")
    alphabet += [" ", " ", "﻿", "￾", "￿", "\U0001f40d", "中", "é"]
    alphabet += list("abcXYZ019 ._/")

    for _ in range(2000):
        s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 24)))
        text = frontmatter.dump({"quote": s})
        assert frontmatter.parse(text)["quote"] == s
        assert yaml.safe_load(text)["quote"] == s  # a real OKF consumer must agree
        assert frontmatter.dump(frontmatter.parse(text)) == text


def test_nested_receipt_shape_round_trips():
    claim, _ = _nasty_claim()
    obj = {okf.CLAIMS_KEY: [claim.to_json()]}
    back = frontmatter.parse(frontmatter.dump(obj))
    assert back == obj
    assert Claim.from_json(back[okf.CLAIMS_KEY][0]) == claim


def test_key_order_is_stable_regardless_of_insertion_order():
    a = {"quote": "q", "source": "sha256:" + "0" * 64, "end": 2, "start": 1}
    b = {"start": 1, "end": 2, "source": "sha256:" + "0" * 64, "quote": "q"}
    assert frontmatter.dump(a) == frontmatter.dump(b)
    keys = [line.split(":")[0] for line in frontmatter.dump(a).strip().split("\n")]
    assert keys == ["source", "start", "end", "quote"]  # spec order, not alphabetical


def test_scalar_types_round_trip():
    obj = {"start": 0, "end": -3, "tags": [], "links": {}, "text": None, "kind": True}
    assert frontmatter.parse(frontmatter.dump(obj)) == obj


def test_output_is_real_yaml():
    """The additive-key promise ("drop the receipts and it is a plain OKF bundle")
    is worthless if a real YAML parser cannot read what we emit."""
    yaml = pytest.importorskip("yaml")
    claim, _ = _nasty_claim()
    obj = {"title": "t", okf.CLAIMS_KEY: [claim.to_json()]}
    assert yaml.safe_load(frontmatter.dump(obj)) == obj


@pytest.mark.parametrize(
    "text",
    [
        "base: &a 1\nother: *a\n",          # anchor + alias
        "key: &anchor value\n",             # anchor
        "key: *alias\n",                    # alias
        "key: |\n  block\n",                # literal block scalar
        "key: >\n  folded\n",               # folded block scalar
        "key: !!str 1\n",                   # tag
        "<<: {a: 1}\n",                     # merge key
        "key: {a: 1}\n",                    # flow mapping
        "key: [1, 2]\n",                    # flow sequence
        "key: value\n\tnested: 1\n",        # tab indentation
        "key: 1\nkey: 2\n",                 # duplicate key
        'key: "unterminated\n',             # multi-line double-quoted scalar
        "key: 'unterminated\n",             # multi-line single-quoted scalar
        "key: value # trailing\nother: yes\n",  # ambiguous plain bool
        "key: 1.5\n",                       # float
        "key: 2026-07-14\n",                # date-like
        "key:\n",                           # bare key with no block
        "? explicit\n: key\n",              # explicit key syntax
        '"quoted key": 1\n',                # quoted key
        "key: value\n  bad: indent\n",      # unexpected indentation
        'key: "a" trailing junk\n',         # trailing content after a scalar
        'key: "\\q"\n',                     # unknown escape
        'key: "\\ud83d"\n',                 # lone surrogate
    ],
)
def test_parser_raises_on_unsupported_yaml(text):
    with pytest.raises(frontmatter.FrontmatterError):
        frontmatter.parse(text)


@pytest.mark.parametrize(
    "obj",
    [
        {"key": 1.5},                 # float: determinism hazard
        {"key": [[1, 2]]},            # nested bare sequence
        {"key": {1, 2}},              # set
        {"yes": 1},                   # ambiguous key
        {"1": 1},                     # int-like key
        {"a b": 1},                   # key needing quotes
        {1: "x"},                     # non-string key
    ],
)
def test_dump_raises_rather_than_guessing(obj):
    with pytest.raises(frontmatter.FrontmatterError):
        frontmatter.dump(obj)


def test_surrogate_pair_escapes_are_joined_on_read():
    # A foreign producer may emit an astral char as a surrogate pair. If we decoded
    # each half independently the quote would become two lone surrogates and every
    # byte comparison against the source would fail.
    assert frontmatter.parse('quote: "\\ud83d\\udc0d"\n')["quote"] == "\U0001f40d"


def test_frontmatter_split_and_join_round_trip():
    body = "# Title\n\nbody with --- inside\nand a: colon\n"
    meta = {"title": "t"}
    doc = frontmatter.join_frontmatter(meta, body)
    assert frontmatter.split_frontmatter(doc) == (meta, body)


def test_unclosed_frontmatter_raises():
    with pytest.raises(frontmatter.FrontmatterError):
        frontmatter.split_frontmatter("---\ntitle: \"t\"\n\nbody\n")


def test_page_without_frontmatter_is_plain_markdown():
    assert frontmatter.split_frontmatter("# hi\n\nbody\n") == ({}, "# hi\n\nbody\n")


# --------------------------------------------------------------------------
# okf: the bundle
# --------------------------------------------------------------------------


def _bundle(tmp_path: Path) -> tuple[Path, Claim, bytes]:
    claim, raw = _nasty_claim()
    plain = Claim(
        id="c-plain",
        text="Emissions are set by the subnet owner.",
        receipts=(Receipt(source=source_id(b"other"), start=0, end=5, quote="other"),),
    )
    pages = [
        Page(path="concepts/emissions.md", title="Emissions", body="Prose.", claims=(plain,)),
        Page(path="concepts/nasty.md", title="Nasty", body="Prose.\r\nWith CRLF.", claims=(claim,)),
    ]
    root = tmp_path / "bundle"
    okf.write_bundle(root, pages, log="compiled")
    return root, claim, raw


def test_write_read_recovers_every_claim_and_receipt_exactly(tmp_path):
    root, claim, raw = _bundle(tmp_path)
    claims, _ = okf.read_bundle(root)
    assert len(claims) == 2

    got = {c.id: c for c in claims}
    assert got["c-nasty"] == claim  # dataclass equality: id, text, and every receipt field

    # The point of the whole file: the recovered quote still verifies against the
    # raw source bytes it was cut from.
    r = got["c-nasty"].receipts[0]
    assert raw[r.start : r.end] == r.quote.encode("utf-8")
    assert r.source == "sha256:" + hashlib.sha256(raw).hexdigest()


def test_bundle_is_okf_shaped(tmp_path):
    root, _, _ = _bundle(tmp_path)
    assert (root / "index.md").is_file()
    assert (root / "log.md").is_file()
    assert (root / "concepts" / "emissions.md").is_file()


def test_dropping_the_additive_key_leaves_a_plain_okf_page(tmp_path):
    yaml = pytest.importorskip("yaml")
    root, _, _ = _bundle(tmp_path)
    text = (root / "concepts" / "nasty.md").read_bytes().decode("utf-8")
    meta, body = frontmatter.split_frontmatter(text)
    assert okf.CLAIMS_KEY in meta
    del meta[okf.CLAIMS_KEY]
    assert yaml.safe_load(frontmatter.dump(meta)) == {"title": "Nasty"}
    assert body


def test_write_is_deterministic_and_page_order_independent(tmp_path):
    claim, _ = _nasty_claim()
    pages = [
        Page(path="concepts/b.md", title="B", body="b", claims=(claim,)),
        Page(path="concepts/a.md", title="A", body="a"),
    ]
    one, two = tmp_path / "one", tmp_path / "two"
    okf.write_bundle(one, pages, log="x")
    okf.write_bundle(two, list(reversed(pages)), log="x")

    def digest(root: Path) -> list[tuple[str, str]]:
        files = sorted(f for f in root.rglob("*") if f.is_file())
        return [
            (f.relative_to(root).as_posix(), hashlib.sha256(f.read_bytes()).hexdigest())
            for f in files
        ]

    assert digest(one) == digest(two)
    assert okf.read_bundle(one) == okf.read_bundle(two)


def test_read_bundle_walks_in_sorted_order(tmp_path):
    pages = [Page(path=f"concepts/{n}.md", title=n, body=n) for n in ("z", "m", "a")]
    root = tmp_path / "bundle"
    okf.write_bundle(root, pages)
    assert [p.path for p in okf.read_pages(root)] == [
        "concepts/a.md",
        "concepts/m.md",
        "concepts/z.md",
        "index.md",
        "log.md",
    ]


def test_body_bytes_are_not_newline_translated(tmp_path):
    root, _, _ = _bundle(tmp_path)
    body = (root / "concepts" / "nasty.md").read_bytes()
    assert b"Prose.\r\nWith CRLF." in body  # text-mode I/O would have rewritten this


@pytest.mark.parametrize("bad", ["/abs.md", "../escape.md", "index.md", "log.md", "no-suffix", ""])
def test_write_bundle_rejects_bad_page_paths(tmp_path, bad):
    with pytest.raises(ValueError):
        okf.write_bundle(tmp_path / "b", [Page(path=bad, title="t")])


def test_bundle_bytes_counts_every_file(tmp_path):
    root, _, _ = _bundle(tmp_path)
    expected = sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
    assert okf.bundle_bytes(root) == expected
    assert okf.bundle_bytes(root) > 0


def test_context_shows_prose_and_claims_but_not_receipts(tmp_path):
    root, _, _ = _bundle(tmp_path)
    _, text = okf.read_bundle(root)
    assert "Emissions are set by the subnet owner." in text
    assert "sha256:" not in text  # the reader is not charged tokens for machinery
    assert okf.CLAIMS_KEY not in text


def test_stripping_a_claim_removes_it_from_the_readable_text(tmp_path):
    """SPEC.md §3 step 1: fabrication is not penalised, it is erased. Stripping has
    to cost the compiler the content, not just a metric."""
    root, _, _ = _bundle(tmp_path)
    pages = okf.read_pages(root)
    keep = [c for p in pages for c in p.claims if c.id == "c-nasty"]
    kept = okf.filter_claims(pages, keep)
    text = okf.render_pages(kept)
    assert "Emissions are set by the subnet owner." not in text
    assert "The source contains a hostile span." in text


def test_bundle_context_respects_the_budget(tmp_path):
    pages = [
        Page(path=f"concepts/p{i}.md", title=f"P{i}", body=" ".join(["word"] * 200))
        for i in range(5)
    ]
    root = tmp_path / "bundle"
    okf.write_bundle(root, pages)

    _, full = okf.read_bundle(root)
    assert count_tokens(full) > 64

    for budget in (0, 1, 16, 64, 256):
        assert count_tokens(okf.bundle_context(root, budget)) <= budget


def test_bundle_context_delegates_to_spec_tokens(monkeypatch, tmp_path):
    """There must be exactly one truncation rule in the repo (spec/tokens.py), or
    the denominator of the score is a lie. Prove bundle_context does not have its
    own."""
    root, _, _ = _bundle(tmp_path)
    seen: dict[str, object] = {}

    stub = pytypes.ModuleType("spec.tokens")

    def fake(text: str, budget: int) -> str:
        seen["text"] = text
        seen["budget"] = budget
        return "TRUNCATED"

    stub.truncate_to_budget = fake  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "spec.tokens", stub)

    assert okf.bundle_context(root, 123) == "TRUNCATED"
    assert seen["budget"] == 123
    assert seen["text"] == okf.read_bundle(root)[1]


# --------------------------------------------------------------------------
# receipt.schema.json: the contract other people implement against
# --------------------------------------------------------------------------


SCHEMA_PATH = Path(__file__).resolve().parent.parent / "spec" / "receipt.schema.json"


def test_schema_matches_the_dataclasses():
    schema = json.loads(SCHEMA_PATH.read_bytes())
    receipt = schema["$defs"]["receipt"]
    claim = schema["$defs"]["claim"]

    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert set(receipt["required"]) == set(Receipt(source="s", start=0, end=1, quote="q").to_json())
    assert set(claim["required"]) == set(Claim(id="i", text="t").to_json())

    assert receipt["properties"]["source"]["pattern"] == "^sha256:[0-9a-f]{64}$"
    assert receipt["properties"]["start"]["minimum"] == 0
    assert receipt["properties"]["end"]["minimum"] == 0
    # An empty quote proves nothing: it would match any span of any source.
    assert receipt["properties"]["quote"]["minLength"] == 1


def test_schema_accepts_a_real_receipt_and_rejects_an_empty_quote():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(SCHEMA_PATH.read_bytes())
    claim, _ = _nasty_claim()
    jsonschema.validate(claim.receipts[0].to_json(), schema)

    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"source": "sha256:" + "0" * 64, "start": 0, "end": 0, "quote": ""}, schema)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"source": "nothash", "start": 0, "end": 1, "quote": "q"}, schema)
