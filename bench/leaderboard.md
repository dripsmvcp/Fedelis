# leaderboard

**NOTHING HAS BEEN MEASURED YET.**

Every cell below is `--` because no compiler has been scored, including ours.
This table is the *shape* of the answer, not the answer — the README says so and
it stays true here until a row is real. It exists now so that the first thing
anyone sees when a number lands is a number, not a plan.

```
fidelity = accuracy_on_held_out_questions / context_tokens_consumed
```

| compiler | fidelity @4k | @16k | @64k | citations verified |
|---|---|---|---|---|
| `fidelis` | -- | -- | -- | -- |
| `llm-wiki-compiler` | -- | -- | -- | -- |
| OKF reference agent | -- | -- | -- | -- |
| naive RAG | -- | -- | -- | -- |

Headline is the AUC across the three budgets — the same shape as sparkinfer's
tok/s across context lengths.

## Before any of this is filled in

Week 1 is a falsification test, not a build (`docs/WEEK-1.md`). If blind
compilation turns out to lose ≲10% of source facts, the thesis is dead, nobody
needs a fidelity gate, and **this table never gets filled in at all** — the repo
gets a negative result and an archive tag. The board is downstream of a number
we have not yet reproduced.

## What each row will mean

* **`llm-wiki-compiler`** (1,746★) is the incumbent and the head-to-head
  opponent. We run it ourselves. **Score the unwilling** — nobody's permission is
  required to run their compiler on our corpus and publish the row.
* A compiler that emits **no receipts at all** is reported as
  `citation_integrity: n/a` and scored on coverage only, **and the table says
  so** — rather than publishing a zero that looks rigged.

## How a row gets here

Rows are produced by `fidelis score` and **never typed by hand**. Each scored run
appends exactly one file:

```
bench/results/<bench_version>-<seed>-<entrant>.json     # RESULT_JSON, one per run
```

`bench/results/` is **append-only**. A run is never edited and never deleted,
including the ones we lose. The table above is a rendering of those files; if the
two ever disagree, the files are right.

Every row carries the seed it was scored on, and the seed is drawn from an
on-chain block hash fixed *after* the bundle is committed (DittoBench's
mechanism, SN118 — credit it, we did not invent it), so a row cannot have been
compiled against the slice it was graded on.

## What a row does not tell you

A receipt proves the quote is really at that offset. **It does not prove the
quote supports the claim.** That is semantic, no string comparison answers it,
and every published attempt at it is judge-based and does not transfer. Read the
README section on this before you read a high `citation_integrity` as "this
bundle is true".
