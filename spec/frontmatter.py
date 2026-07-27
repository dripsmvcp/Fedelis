"""A strict, minimal, deterministic reader/writer for the YAML subset we emit.

OKF frontmatter is YAML. The scoring path is stdlib-only (SPEC.md §5), and the
stdlib has no YAML. So this file is the YAML: exactly the subset a bundle needs
(nested maps, lists of maps, strings, ints, bools, null) and not one construct
more.

Two properties are load-bearing:

1. LOSSLESS STRINGS. A receipt quote is verified byte-for-byte against the raw
   source (SPEC.md §1). A lossy escape here silently breaks every receipt in the
   repo -- the quote would still *look* right and would no longer *be* right.
   So every string is emitted as a single-line double-quoted scalar: newlines,
   tabs, CR, NUL, C0/C1 controls, the YAML-1.1 line breaks (NEL, LS, PS), BOM,
   quotes and backslashes are escaped; everything else is written as raw UTF-8.
   Single-line means no line folding, which means leading and trailing spaces
   survive.

2. STRICTNESS. Anything outside the subset RAISES. A permissive parser that
   guesses (is `no` a bool? is `2026-07-14` a date? is `007` an int?) is a
   correctness hole, and the hole is in the one file that must not have one.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

FRONTMATTER_DELIM = "---"


class FrontmatterError(ValueError):
    """Base for everything this module refuses to do."""


class UnsupportedYAML(FrontmatterError):
    """Read side: the document uses a construct outside the supported subset."""


class UnsupportedValue(FrontmatterError):
    """Write side: the object contains something we cannot emit losslessly."""


# Emission order. Determinism requires a total order on keys; a *readable*
# determinism requires it not be raw alphabetical, or a receipt would come out
# as (end, quote, source, start). Known keys go first in spec order, unknown
# keys sort after them by name. Pure function of the key set either way.
_KEY_ORDER: tuple[str, ...] = (
    "okf_version",
    "title",
    "id",
    "kind",
    "summary",
    "text",
    "claim",
    "source",
    "start",
    "end",
    "quote",
    "receipts",
    "pages",
    "tags",
    "links",
    "fidelis_claims",
)
_KEY_RANK = {k: i for i, k in enumerate(_KEY_ORDER)}

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-]*\Z")
_KEY_LINE_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_.\-]*):(?:[ \t]+(.*))?\Z", re.DOTALL)
_INT_RE = re.compile(r"-?[0-9]+\Z")

# Plain scalars whose type YAML implementations disagree about. We do not guess.
_AMBIGUOUS_PLAIN = {
    "y", "n", "yes", "no", "on", "off", "true", "false", "null", "none", "~",
}
_ACCEPTED_PLAIN: dict[str, Any] = {"true": True, "false": False, "null": None}

_INDICATORS = "|>&*!%@`,?:"

_DQ_ESCAPES = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "n": "\n",
    "t": "\t",
    "r": "\r",
    "b": "\b",
    "f": "\f",
    "v": "\v",
    "0": "\0",
    "a": "\a",
    "e": "\x1b",
    " ": " ",
    "N": "\x85",
    "_": "\xa0",
    "L": "\u2028",
    "P": "\u2029",
}

# Escaped on output because a raw occurrence is treated as a LINE BREAK by YAML 1.1
# parsers such as PyYAML (LS, PS), which would fold and destroy the byte sequence,
# or because it is a byte-order mark. NEL (x85) is already caught as a C1 control.
_FORCE_ESCAPE = {"\u2028", "\u2029", "\ufeff"}


def _printable(o: int) -> bool:
    """YAML 1.2 c-printable:

        #x9 | #xA | #xD | [#x20-#x7E] | #x85 | [#xA0-#xD7FF]
            | [#xE000-#xFFFD] | [#x10000-#x10FFFF]

    Anything outside it must be escaped or the document is not YAML at all --
    PyYAML rejects the stream outright. The easy miss here is U+FFFE/U+FFFF: they
    are ordinary-looking BMP codepoints, they can legitimately appear in a source
    document, and they fall outside [#xE000-#xFFFD]. (x9/xA/xD are handled as
    named escapes before this is called.)
    """
    return (
        0x20 <= o <= 0x7E
        or o == 0x85
        or 0xA0 <= o <= 0xD7FF
        or 0xE000 <= o <= 0xFFFD
        or 0x10000 <= o <= 0x10FFFF
    )


# --------------------------------------------------------------------------
# Write
# --------------------------------------------------------------------------


def dump(obj: Mapping[str, Any]) -> str:
    """Serialise a mapping to the YAML subset. Output is a pure function of the
    object's contents -- not of its key insertion order."""
    if not isinstance(obj, Mapping):
        raise UnsupportedValue(f"top level must be a mapping, got {type(obj).__name__}")
    lines: list[str] = []
    _dump_map(obj, 0, lines)
    return "".join(line + "\n" for line in lines)


def _sorted_keys(obj: Mapping[str, Any]) -> list[str]:
    for k in obj:
        if not isinstance(k, str):
            raise UnsupportedValue(f"key must be a string, got {type(k).__name__}")
        if not _KEY_RE.match(k) or k in _AMBIGUOUS_PLAIN or _INT_RE.match(k):
            raise UnsupportedValue(f"unsupported key: {k!r}")
    return sorted(obj, key=lambda k: (_KEY_RANK.get(k, len(_KEY_ORDER)), k))


def _dump_map(obj: Mapping[str, Any], indent: int, out: list[str]) -> None:
    pad = " " * indent
    for key in _sorted_keys(obj):
        value = obj[key]
        if isinstance(value, Mapping):
            if not value:
                out.append(f"{pad}{key}: {{}}")
            else:
                out.append(f"{pad}{key}:")
                _dump_map(value, indent + 2, out)
        elif isinstance(value, (list, tuple)):
            if not value:
                out.append(f"{pad}{key}: []")
            else:
                out.append(f"{pad}{key}:")
                _dump_seq(value, indent + 2, out)
        else:
            out.append(f"{pad}{key}: {_dump_scalar(value)}")


def _dump_seq(items: Any, indent: int, out: list[str]) -> None:
    pad = " " * indent
    for item in items:
        if isinstance(item, Mapping):
            if not item:
                out.append(f"{pad}- {{}}")
                continue
            sub: list[str] = []
            _dump_map(item, indent + 2, sub)
            # The first key of the item shares the line with the "- " marker; the
            # rest align under it at indent+2, which is exactly how it was dumped.
            out.append(f"{pad}- {sub[0][indent + 2:]}")
            out.extend(sub[1:])
        elif isinstance(item, (list, tuple)):
            raise UnsupportedValue("nested sequences are outside the supported subset")
        else:
            out.append(f"{pad}- {_dump_scalar(item)}")


def _dump_scalar(value: Any) -> str:
    if isinstance(value, bool):  # before int: bool is an int subclass
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        return _dump_str(value)
    if isinstance(value, float):
        # Deliberate. Float text is a determinism and round-trip hazard and no
        # part of the receipt format needs one. Use an int or a string.
        raise UnsupportedValue("floats are outside the supported subset")
    raise UnsupportedValue(f"cannot emit {type(value).__name__}")


def _dump_str(s: str) -> str:
    out = ['"']
    for ch in s:
        o = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ch == "\r":
            out.append("\\r")
        elif 0xD800 <= o <= 0xDFFF:
            # Not encodable as UTF-8, so it cannot be a span of any real source.
            # Writing it raw would crash the encoder and escaping it would
            # round-trip asymmetrically (the parser refuses lone surrogates).
            raise UnsupportedValue(f"lone surrogate U+{o:04X} is not valid UTF-8")
        elif not _printable(o) or 0x80 <= o <= 0x9F or ch in _FORCE_ESCAPE:
            # The C1 range is escaped even though c-printable permits NEL (x85):
            # YAML 1.1 parsers treat NEL as a LINE BREAK inside a scalar and fold
            # it, which silently rewrites the quote.
            out.append(f"\\u{o:04X}")
        else:
            # Raw UTF-8, including astral planes. Emoji must NOT go out as a
            # surrogate pair: YAML parsers decode \uXXXX escapes independently
            # and would hand back two lone surrogates.
            out.append(ch)
    out.append('"')
    return "".join(out)


# --------------------------------------------------------------------------
# Read
# --------------------------------------------------------------------------


class _Line:
    __slots__ = ("indent", "text", "no")

    def __init__(self, indent: int, text: str, no: int) -> None:
        self.indent = indent
        self.text = text
        self.no = no


def parse(text: str) -> dict[str, Any]:
    """Parse the YAML subset. Raises UnsupportedYAML on anything else."""
    lines = _scan(text)
    if not lines:
        return {}
    if lines[0].indent != 0:
        raise UnsupportedYAML(f"line {lines[0].no}: document must start at column 0")
    value, i = _parse_map(lines, 0, 0)
    if i != len(lines):
        raise UnsupportedYAML(f"line {lines[i].no}: unexpected content")
    return value


def _scan(text: str) -> list[_Line]:
    out: list[_Line] = []
    for no, raw in enumerate(text.split("\n"), start=1):
        if raw.endswith("\r"):  # CRLF is a YAML line break; our quotes escape CR
            raw = raw[:-1]
        stripped = raw.lstrip(" ")
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(stripped)
        if "\t" in raw[:indent]:
            raise UnsupportedYAML(f"line {no}: tab in indentation")
        if raw.lstrip().startswith(("---", "...")):
            raise UnsupportedYAML(f"line {no}: document markers are not supported here")
        out.append(_Line(indent, stripped, no))
    return out


def _parse_map(lines: list[_Line], i: int, indent: int) -> tuple[dict[str, Any], int]:
    obj: dict[str, Any] = {}
    while i < len(lines):
        line = lines[i]
        if line.indent < indent:
            break
        if line.indent > indent:
            raise UnsupportedYAML(f"line {line.no}: unexpected indentation")
        if line.text.startswith("- ") or line.text == "-":
            break
        m = _KEY_LINE_RE.match(line.text)
        if not m:
            raise UnsupportedYAML(f"line {line.no}: not a supported mapping entry: {line.text!r}")
        key = m.group(1)
        if key in obj:
            raise UnsupportedYAML(f"line {line.no}: duplicate key {key!r}")
        rest = m.group(2) or ""
        if rest.lstrip().startswith("#"):
            rest = ""
        i += 1
        if rest:
            obj[key] = _parse_scalar(rest, line.no)
            continue
        # A bare `key:` must be followed by a nested block. A sequence may sit at
        # the parent's indent (legal YAML) or deeper; a map must be deeper.
        if i < len(lines) and lines[i].indent > indent:
            nxt = lines[i]
            if nxt.text.startswith("- ") or nxt.text == "-":
                obj[key], i = _parse_seq(lines, i, nxt.indent)
            else:
                obj[key], i = _parse_map(lines, i, nxt.indent)
        elif i < len(lines) and lines[i].indent == indent and (
            lines[i].text.startswith("- ") or lines[i].text == "-"
        ):
            obj[key], i = _parse_seq(lines, i, indent)
        else:
            raise UnsupportedYAML(
                f"line {line.no}: `{key}:` has no value; write an explicit null, [] or {{}}"
            )
    return obj, i


def _parse_seq(lines: list[_Line], i: int, indent: int) -> tuple[list[Any], int]:
    items: list[Any] = []
    while i < len(lines):
        line = lines[i]
        if line.indent < indent:
            break
        if line.indent > indent:
            raise UnsupportedYAML(f"line {line.no}: unexpected indentation")
        if not (line.text.startswith("- ") or line.text == "-"):
            break
        rest = line.text[2:] if line.text.startswith("- ") else ""
        if rest.lstrip().startswith("#"):
            rest = ""
        if not rest:
            # `-` alone: the item is the block beneath it.
            if i + 1 >= len(lines) or lines[i + 1].indent <= indent:
                raise UnsupportedYAML(f"line {line.no}: empty sequence item")
            nxt = lines[i + 1]
            if nxt.text.startswith("- ") or nxt.text == "-":
                item, i = _parse_seq(lines, i + 1, nxt.indent)
            else:
                item, i = _parse_map(lines, i + 1, nxt.indent)
            items.append(item)
            continue
        if _KEY_LINE_RE.match(rest) or _is_bare_key(rest):
            # `- key: value`: the item is a map whose first key is on this line
            # and whose remaining keys are indented to where that key starts.
            inner = indent + 2
            lines[i] = _Line(inner, rest, line.no)
            item, i = _parse_map(lines, i, inner)
            items.append(item)
            continue
        items.append(_parse_scalar(rest, line.no))
        i += 1
    return items, i


def _is_bare_key(text: str) -> bool:
    return bool(re.match(r"[A-Za-z_][A-Za-z0-9_.\-]*:\Z", text))


def _parse_scalar(rest: str, no: int) -> Any:
    if rest[0] == '"':
        value, end = _scan_double_quoted(rest, no)
        _check_trailing(rest[end:], no)
        return value
    if rest[0] == "'":
        value, end = _scan_single_quoted(rest, no)
        _check_trailing(rest[end:], no)
        return value

    v = rest.rstrip(" \t")
    if v == "[]":
        return []
    if v == "{}":
        return {}
    if v[0] in _INDICATORS or v[0] in "[]{}":
        raise UnsupportedYAML(
            f"line {no}: unsupported construct (anchor, alias, tag, flow collection "
            f"or block scalar): {v!r}"
        )
    if " #" in v:
        raise UnsupportedYAML(f"line {no}: ambiguous inline comment in a plain scalar")
    if ": " in v or v.endswith(":"):
        raise UnsupportedYAML(f"line {no}: ambiguous ':' in a plain scalar; quote it")
    if v in _ACCEPTED_PLAIN:
        return _ACCEPTED_PLAIN[v]
    if v.lower() in _AMBIGUOUS_PLAIN:
        raise UnsupportedYAML(f"line {no}: ambiguous plain scalar {v!r}; quote it")
    if _INT_RE.match(v):
        return int(v)
    if v[0] in "-+.0123456789":
        # Looks numeric but is not a plain integer: float, exponent, hex, octal,
        # sexagesimal, date. Every YAML version types these differently.
        raise UnsupportedYAML(f"line {no}: ambiguous numeric-looking scalar {v!r}; quote it")
    return v


def _check_trailing(tail: str, no: int) -> None:
    tail = tail.strip()
    if tail and not tail.startswith("#"):
        raise UnsupportedYAML(f"line {no}: trailing content after quoted scalar: {tail!r}")


def _scan_double_quoted(s: str, no: int) -> tuple[str, int]:
    out: list[str] = []
    i = 1
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == '"':
            return "".join(out), i + 1
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        i += 1
        if i >= n:
            break
        e = s[i]
        if e in _DQ_ESCAPES:
            out.append(_DQ_ESCAPES[e])
            i += 1
            continue
        if e in "xuU":
            width = {"x": 2, "u": 4, "U": 8}[e]
            digits = s[i + 1 : i + 1 + width]
            if len(digits) != width or any(c not in "0123456789abcdefABCDEF" for c in digits):
                raise UnsupportedYAML(f"line {no}: bad \\{e} escape")
            cp = int(digits, 16)
            i += 1 + width
            if 0xD800 <= cp <= 0xDBFF:
                # A foreign producer may emit astral chars as a surrogate pair.
                # Join it, or the quote decodes to two lone surrogates and every
                # byte comparison against the source fails.
                if s[i : i + 2] != "\\u":
                    raise UnsupportedYAML(f"line {no}: lone high surrogate in escape")
                low = s[i + 2 : i + 6]
                if len(low) != 4:
                    raise UnsupportedYAML(f"line {no}: bad surrogate pair")
                lo = int(low, 16)
                if not 0xDC00 <= lo <= 0xDFFF:
                    raise UnsupportedYAML(f"line {no}: bad surrogate pair")
                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00)
                i += 6
            elif 0xDC00 <= cp <= 0xDFFF:
                raise UnsupportedYAML(f"line {no}: lone low surrogate in escape")
            out.append(chr(cp))
            continue
        raise UnsupportedYAML(f"line {no}: unsupported escape \\{e}")
    # Reaching here means no closing quote on this line. Multi-line double-quoted
    # scalars fold whitespace, which is lossy for a quote, so we never emit them
    # and refuse to read them.
    raise UnsupportedYAML(f"line {no}: unterminated or multi-line double-quoted scalar")


def _scan_single_quoted(s: str, no: int) -> tuple[str, int]:
    out: list[str] = []
    i = 1
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "'":
            if i + 1 < n and s[i + 1] == "'":
                out.append("'")
                i += 2
                continue
            return "".join(out), i + 1
        out.append(ch)
        i += 1
    raise UnsupportedYAML(f"line {no}: unterminated or multi-line single-quoted scalar")


# --------------------------------------------------------------------------
# Frontmatter block
# --------------------------------------------------------------------------


def split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Split `---\\n<yaml>---\\n<body>`. A document with no frontmatter is a
    plain markdown page: ({}, text). An UNCLOSED frontmatter block is an error,
    not a page that happens to start with a rule."""
    if not text.startswith(FRONTMATTER_DELIM):
        return {}, text
    first, sep, remainder = text.partition("\n")
    if not sep or first.rstrip("\r").strip() != FRONTMATTER_DELIM:
        return {}, text
    buf: list[str] = []
    rest = remainder
    while True:
        line, sep, rest = rest.partition("\n")
        if not sep:
            raise UnsupportedYAML("unterminated frontmatter block")
        if line.rstrip("\r").strip() == FRONTMATTER_DELIM:
            return parse("\n".join(buf)), rest
        buf.append(line)


def join_frontmatter(meta: Mapping[str, Any], body: str) -> str:
    """Inverse of split_frontmatter. Empty metadata emits no block at all, so a
    page with nothing to declare stays plain markdown."""
    if not meta:
        return body
    return f"{FRONTMATTER_DELIM}\n{dump(meta)}{FRONTMATTER_DELIM}\n{body}"
