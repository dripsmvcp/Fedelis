# Fidelis

**The knowledge compiler that loses the least.**

Sources in. A compiled, cited knowledge bundle out. Every claim carries a
receipt you can check with a string comparison — no model, no judge, no trust.

> `sparkinfer`: more tokens per second.
> `fidelis`: more right answers per token of context — with receipts.

Both are performance repos. One makes each token cheaper to produce. This one
makes fewer tokens *necessary* to answer.

---

## Status

**Pre-alpha. The Week-1 falsification test has PASSED.** The thesis survived —
conditionally, and the condition is the finding. Full write-up:
[`docs/WEEK-1-RESULT.md`](./docs/WEEK-1-RESULT.md).

> **Blind compilation destroys knowledge if and only if the compiler is under
> compression pressure. Unconstrained, it destroys almost nothing.**

Same corpus, same seeds, same reader, same compiler. The **only** variable is
whether the compiler had a size budget (n=4 seeds each):

| blind compiler | compression | coverage | **fact loss** | verdict |
|---|---|---|---|---|
| no size budget | 1.27× (it *expanded*) | 0.99 | **6.2%** (σ 4.1) | thesis dead |
| size budget (the SPEC floor) | 0.60× | 0.55 | **64.6%** (σ 1.9) | **thesis holds** |

WiCER (arXiv 2605.07068) reports 53–60% loss. **We reproduce it at 64.6% ± 1.9%**
— and we nearly failed to, because a compiler with no size budget doesn't
compile at all; it restates the corpus and loses nothing. *That* is why this
problem keeps getting waved away.

The consequence: **the compression floor is not an anti-cheat knob. It is the
experimental condition that creates the phenomenon.**

The leaderboard below is still the shape of the answer, not the answer.

## The number

```
fidelity = accuracy_on_held_out_questions / context_tokens_consumed
```

A frozen reader model answers held-out questions using **only** the compiled
bundle. Higher is better. Merge iff it goes up.

| compiler | fidelity @4k | @16k | @64k | citations verified |
|---|---|---|---|---|
| `fidelis` | — | — | — | — |
| `llm-wiki-compiler` | — | — | — | — |
| OKF reference agent | — | — | — | — |
| naive RAG | — | — | — | — |

Losses get published too. A benchmark you only run when you win is a press
release.

## Why this exists

In June 2026 Google published the [Open Knowledge Format][okf] — the standard
for the compiled knowledge bundles agents read from. It was adopted fast, and
it **deliberately leaves verification out**. From its own issue tracker:

> "The permissive consumption model accepts any content at any quality level.
> This is the right policy for an interchange format, but it provides no
> guidance for production pipelines that need to verify knowledge quality
> before routing it downstream."
> — [OKF issue #95][okf95]

Dozens of tools shipped around it in eight weeks. **Every one is a producer.
They all write knowledge. None of them check it.**

And the checking matters, measurably: when an AI compiles sources into a
knowledge base with no verification step, **53–60% of source facts are lost or
corrupted** ([WiCER, arXiv 2605.07068][wicer], 17 domains / 6,800 questions) —
and the output still reads as authoritative.

An agent that *forgot* something tells you. An agent working from a
confidently-wrong knowledge base doesn't. It acts.

## The receipt

```yaml
claim: "Unlabeled work pays nothing on this subnet."
receipts:
  - source: sha256:9f2b1c…            # content hash of the raw source
    start: 4821                        # byte offset
    end: 4903
    quote: "defaultLabelMultiplier: 0" # the exact bytes at [start, end)
```

Verification, in full:

```python
raw = read_source_bytes(source)
assert sha256(raw) == source
assert raw[start:end] == quote.encode("utf-8")
```

That's the whole check. Microseconds. A stranger can run it.

**A claim whose receipt doesn't verify is stripped from the bundle before
scoring.** Fabrication isn't penalised — it deletes your own content, which is
strictly worse for you. And a compression floor stops you winning by copying
the corpus in. You cannot invent, and you cannot copy. What's left is the real
skill: extract, dedupe, resolve contradictions, structure, link.

## What this does NOT do — read this before you file an issue

**A receipt proves the quote is real. It does not prove the quote supports the
claim.** That is a semantic question and no amount of string comparison answers
it. A compiler can cite a genuine sentence that does not support what it
asserts, and `fidelis` will pass it.

We don't attempt it, deliberately. Every published attempt at automated
citation-*support* checking is judge-based and doesn't hold up: attribution
scorers collapse from AUROC 0.90 to 0.53 across datasets
([arXiv 2606.23915][aws]), and LLM citation verifiers show *negative*
inter-rater reliability ([arXiv 2607.08700][verifier]).

That's why this seat was empty. Everyone reached for semantic judgement, and
semantic judgement doesn't transfer. We take the narrower, sound core instead:

| | Deterministic? | Here? |
|---|---|---|
| Citation existence — is the quote really at that offset? | yes, string math | ✅ |
| Coverage — did the compiler keep the facts? | yes, the generator planted them | ✅ |
| Citation support — does the quote *support* the claim? | **no** | ❌ |

## Prior art we're standing on

* **[RIKER][riker]** (arXiv 2601.08847) — "paradigm inversion": generate
  documents *from* known ground truth so the answer key is free and the corpus
  regenerates from a seed. Our corpus design is theirs.
* **DittoBench** (Bittensor SN118) — judge-free deterministic scoring, and
  seeds derived from an **on-chain block hash fixed after the miner commits**,
  so you can't compile against the slice you'll be graded on. We copy that
  mechanism outright (`fidelis commit` / `fidelis reveal`, SPEC.md §4), and
  its grader-hygiene commands too (`fidelis graderaudit` / `fidelis gstudy`).
  It is table stakes, not our invention.
* **[`llm-wiki-compiler`][lwc]** (1,746★) — the strongest compiler in the
  space, and our head-to-head opponent. It already emits line-range citations.
  What it lacks is an outside referee: it grades its own output with an LLM
  judge, and its citation grammar carries a *pointer* with no *quoted text* —
  so it can verify a line range exists, never that the text there says what the
  claim says.

## Contributing

The **submission surface is open and machine-merged**: a PR improves the
compiler or adds a corpus, CI scores it, and it merges **iff the number goes
up** — with no review comment from a maintainer.

The **scorer is maintainer-only**, for one reason: *a contributor edit to the
scorer can never be trusted by the scorer.* Same boundary as sparkinfer's
`eval/` and `bench/scripts/`.

See [`docs/MINING.md`](./docs/MINING.md) for the label scheme, the merge rules,
and the anti-gaming design.

## Docs

| | |
|---|---|
| [`CLAUDE.md`](./CLAUDE.md) | orientation for a fresh session |
| [`ROADMAP.md`](./ROADMAP.md) | phases; week 1 is a falsification test |
| [`docs/DECISIONS.md`](./docs/DECISIONS.md) | why this exists, and five arguments that are **wrong** |
| [`docs/RESEARCH.md`](./docs/RESEARCH.md) | the evidence base and full prior-art map |
| [`docs/SPEC.md`](./docs/SPEC.md) | the receipt format and scoring contract |
| [`docs/DESIGN.md`](./docs/DESIGN.md) | corpus generation, scorer, compiler |
| [`docs/MINING.md`](./docs/MINING.md) | the merge gate |

[okf]: https://github.com/GoogleCloudPlatform/knowledge-catalog
[okf95]: https://github.com/GoogleCloudPlatform/knowledge-catalog/issues/95
[wicer]: https://arxiv.org/abs/2605.07068
[aws]: https://arxiv.org/abs/2606.23915
[verifier]: https://arxiv.org/abs/2607.08700
[riker]: https://arxiv.org/abs/2601.08847
[lwc]: https://github.com/atomicstrata/llm-wiki-compiler
