"""THE PRODUCT: sources in -> cited OKF bundle out. docs/DESIGN.md §The compiler.

This package is the thing the repo exists to improve. It is open to
contribution (docs/MINING.md): a PR here merges iff the number goes up. The
scorer that computes the number (spec/, score/, gen/) is maintainer-only and
this package must never be imported by it -- the one-way dependency IS the
trust boundary.

The pipeline, and where the difficulty lives:

    chunk    -- slice sources, KEEPING byte offsets (compile_naive throws them
                away on purpose; we are the compiler it stands in for)
    extract  -- an LLM proposes claims, each with a supporting quote
    locate   -- the hard part. LLMs paraphrase; receipts demand literal bytes.
                The proposed quote is only a SEARCH KEY: the emitted receipt
                always quotes the exact bytes found in the source, or the claim
                is DISCARDED. A claim that cannot quote its source is never
                published. Ship fewer, harder claims.
    pages    -- cluster claims into OKF pages
    emit     -- write the bundle, then run the repo's own verifier over it and
                refuse to ship anything that fails its own gate

`compile_naive` stays untouched next door: it is the frozen Week-1 baseline
that measures what blind compilation loses. This package is the answer to it.
"""

from compile.chunk import Chunk, chunk_corpus, chunk_document
from compile.emit import CompileConfig, CompileReport, compile_verified
from compile.extract import LLMError, Proposal, ollama_client
from compile.locate import Located, locate
from compile.pages import CitedClaim, cluster_pages

__all__ = [
    "Chunk",
    "chunk_corpus",
    "chunk_document",
    "CompileConfig",
    "CompileReport",
    "compile_verified",
    "LLMError",
    "Proposal",
    "ollama_client",
    "Located",
    "locate",
    "CitedClaim",
    "cluster_pages",
]
