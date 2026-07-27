"""compile_naive -- the BAD compiler. It is the thing being measured.

WEEK-1.md §3: chunk -> ask an LLM to write pages -> emit. NO verification, NO
receipts. This is what everyone currently ships, and its fact-loss rate is the
number the Week-1 gate turns on (WiCER, arXiv 2605.07068: 53-60%).

DO NOT IMPROVE IT. Adding retrieval, receipts, span location, or a
retry-until-the-output-parses loop launders the model's fact loss out of the
measurement, and the experiment then under-reports loss -- which would tell us
the thesis is dead when it is not. Losing facts is this module's *function*.

It lives outside score/ and gen/ because it is allowed to do what they are
forbidden to do: call an LLM and be non-deterministic. It is throwaway. It is
NOT compile/, the product, which is not built until the Week-1 gate passes.

Every claim it emits carries `receipts=()`. Under SPEC.md §3 step 1 a claim with
zero verifying receipts is stripped, so this compiler scores citation_integrity
0.0 by construction. In the Week-1 experiment stripping is DISABLED by the
caller -- we want the blind-compilation fact-loss number, not a trivial zero.
"""

from compile_naive.compile import (
    Chunk,
    ChunkFailure,
    Client,
    Extraction,
    LLMError,
    NaiveConfig,
    NaiveReport,
    chunk_corpus,
    chunk_document,
    cluster_pages,
    compile_corpus,
    ollama_client,
    parse_page,
    strip_think,
)

__all__ = [
    "Chunk",
    "ChunkFailure",
    "Client",
    "Extraction",
    "LLMError",
    "NaiveConfig",
    "NaiveReport",
    "chunk_corpus",
    "chunk_document",
    "cluster_pages",
    "compile_corpus",
    "ollama_client",
    "parse_page",
    "strip_think",
]
