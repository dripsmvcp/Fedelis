# ROADMAP

Read `CLAUDE.md` and `docs/DECISIONS.md` first.

The order is not negotiable. **Week 1 is a falsification test, not a build.**
Two prior attempts at this project (`Cydoo-Robot/WikiBench`,
`devjothish/llm-kb-bench`) started with the fun part and were abandoned within
hours. We start with the part that can kill the project.

---

## Week 1 — Falsify the thesis

**Goal: find out whether the problem is real, before building a product for it.**

WiCER (arXiv 2605.07068) reports that blind compilation loses or corrupts
**53–60% of source facts**. That number is load-bearing for the entire pitch
and **we have not reproduced it**. WiCER's own scoring used an LLM judge, and
no code is findable.

Build the smallest thing that tests it:

- [ ] **Corpus generator v0** — seeded, deterministic, no LLM. A fact graph →
      documents → question set + gold answers. 20 documents is enough.
      (`gen/facts.py`, `gen/render.py`, `gen/questions.py`)
- [ ] **Receipt verifier** — `raw[start:end] == quote`. ~50 lines. Pure string
      math. (`score/verify.py`)
- [ ] **Frozen reader harness** — local open-weights, pinned by hash, `T=0`,
      sees only the bundle. (`score/read.py`)
- [ ] **Mechanical grader** — normalised exact match / token-F1 / numeric
      tolerance. **No LLM judge.** (`score/grade.py`)
- [ ] **The experiment**: compile the corpus with a naive LLM compiler (no
      verification), then measure how many planted facts survive.

### The decision gate

| Outcome | Action |
|---|---|
| Loss rate is **large** (≳30%) | The problem is real. You now have a number a stranger can re-run. **Proceed to Week 2.** |
| Loss rate is **small** (≲10%) | **The thesis is dead. Stop.** Blind compilation works fine and nobody needs a fidelity gate. Write up the negative result — it is genuinely useful — and pick a different project. |

**Do not skip this gate. Do not rationalise past it.** One week to find out
costs nothing; six months to find out costs the year.

### ✅ GATE PASSED — see [`docs/WEEK-1-RESULT.md`](./docs/WEEK-1-RESULT.md)

**Measured fact loss: 64.6% ± 1.9% (n=4 seeds).** WiCER's 53–60% reproduces.

But the gate was nearly failed, and *how* is the finding:

> **Blind compilation destroys knowledge iff the compiler is under compression
> pressure.** With **no size budget** the same compiler *expands* the corpus
> (1.27×), keeps ~every fact (coverage 0.99) and loses only **6.2%** — the gate
> would have read THESIS DEAD. Give it the SPEC's size budget and loss jumps to
> **64.6%**.

**Consequence for the rest of the roadmap: `FLOOR` is not an anti-cheat knob, it
is the experimental condition.** It creates the phenomenon. Week 2 must
recalibrate it with the same rigour as the scorer — it is currently
mis-calibrated for small corpora (fixed OKF overhead dominates a 4 KB bundle, so
the achieved compression was 0.60×, not the 0.25× asked for).

~~Still owed~~ **Paid** (Week 2): both debts are measured and published —
- the `--difficulty hard` sweep: **loss 66.6% ± 4.0, control arm 81.3%,
  THESIS_HOLDS** on hard/20-docs (4.2× the corpus, 4.4× the questions) —
  [`bench/results/hard-20docs-3seeds.json`](./bench/results/hard-20docs-3seeds.json).
  The reproduction now holds *in scale*, not just in kind.
- the scale-up at `default`/20-docs measured **25.8% ± 3.1** but its control
  arm (78.5%) is below WEEK-1's 80% floor — published with the warning
  attached, not quietly rerolled
  ([`scaleup-default-20docs-3seeds.json`](./bench/results/scaleup-default-20docs-3seeds.json)).

---

## Week 2 — The scorer, hardened

Assuming Week 1 passed.

- [x] **Compression floor** — reject bundles that copy the corpus in.
      **Recalibrated and FLIPPED**: see [`docs/FLOOR-CALIBRATION.md`](./docs/FLOOR-CALIBRATION.md)
      — the dose-response curve, the Week-1 replication under `bench_version
      "1"` (63.9% ± 1.0 vs 64.6% ± 1.9), and the scale-up measurement that
      settled it (on-disk 0.25 unreachable by every honest bundle at every
      scale tried; the two views do not converge). The gate now reads
      `content_compression < 0.25` (SPEC.md §3 step 2), with on-disk
      `compression` reported. Anti-cheat pinned by tests in both directions.
- [x] **Commit–reveal seeding** — bundle hash-committed *before* the seed is
      drawn from an on-chain block hash. (Mechanism from DittoBench/SN118 —
      **credited in the README**.) *Implemented: `spec/commit.py`,
      `fidelis commit` / `fidelis reveal`; the derivation is stated in
      `docs/SPEC.md` §4 so a stranger can re-derive both numbers. Fetching
      the beacon from the chain and wiring it into the PR flow is Week 5/6
      work — the derivation is frozen first because it is the part other
      people implement against.*
- [x] **Determinism CI** — assert two runs of `(bundle, corpus, seed,
      bench_version)` produce byte-identical output. This is the contract.
      *(`.github/workflows/ci.yml`, the "determinism (THE CONTRACT)" job +
      `make determinism`.)*
- [x] **`fidelis graderaudit`** — publish the grader's own **false-negative
      rate**. If the matcher wrongly rejects 12% of correct answers, everyone
      must know before trusting a 2-point delta.
      *(Published: [`bench/results/graderaudit.json`](./bench/results/graderaudit.json)
      — FN 10.0% (soft 5.0%), FP 11.1% over 29 adversarial cases.)*
- [x] **`fidelis gstudy`** — variance decomposition across seeds and items.
      **This is the check that tells you whether the benchmark is real:** if
      seed variance swamps compiler variance, the board is noise and cannot
      discriminate. Fix it or admit it.
      *(Implemented: `score/gstudy.py` — crossed systems × seeds ANOVA,
      G-coefficients, exit 1 = BOARD_IS_NOISE. Published on the committed
      results: [`gstudy-week1-bv0.json`](./bench/results/gstudy-week1-bv0.json)
      Eρ² 0.998, [`gstudy-sweep-bv1.json`](./bench/results/gstudy-sweep-bv1.json)
      Eρ² 0.956 — both BOARD_DISCRIMINATES, seed main-effect ≈ 0. Honest
      limit: both designs compare doses of ONE compiler sitting far apart;
      the verdict that matters is the re-run when ≥3 distinct compilers are
      on the board — Week 4 must re-run it and gate the board on the answer.
      Experiment rows now record per-item scores, so future runs also split
      residual into question-sampling noise vs the rest.)*
- [x] `RESULT_JSON` on stdout (sparkinfer's convention). *(`score/report.py`.)*
- [x] **Question-set hardening** (added by `docs/METRIC-DESIGN.md`, not in the
      original plan): multihop question kind, question-mix floor
      (`gen/mix.py`, `fidelis gen --strict-mix`), structure-ablation guard
      (`fidelis ablationguard`). `BENCH_VERSION` is now `"1"`; the question
      set is epoch-keyed so `--bench-version 0` still reproduces the Week-1
      answer key.

The §6 debts from `docs/WEEK-1-RESULT.md` are paid: the corpus **scale-up**
and the `--difficulty hard` sweep ran (see the Week-1 section above for the
numbers), and the scale-up settled the `content_compression` gate flip
(`docs/FLOOR-CALIBRATION.md`). Week 2 is **closed**, except that the
default/20-docs control arm (78.5% < 80%) leaves a generator/reader question
open in that regime — it blocks nothing, but it is named here rather than
forgotten.

---

## Week 3 — The compiler (the product)

- [x] `compile/chunk.py`, `compile/extract.py` — chunking keeps byte offsets
      from the first step (the exact provenance `compile_naive` throws away on
      purpose); extraction asks the model for `{text, quote}` pairs.
- [x] **`compile/locate.py` — the hard part.** Implemented as predicted: a
      retrieve-then-quote loop. The proposed quote is only a SEARCH KEY — the
      receipt always quotes the exact bytes found in the source (two
      deterministic tiers: exact find, then whitespace-tolerant token-run;
      no fuzzy matching, no thresholds), with one bounded requote retry, and
      **the claim is discarded if nothing literal is found**.
- [x] `compile/pages.py` — v0 clusters by model-given title and deduplicates
      by claim text. Entity resolution and cross-linking are NOT in v0; they
      are open miner surface, on purpose.
- [x] `compile/emit.py` — OKF bundle with receipts under `fidelis_claims`,
      then the compiler runs the repo's own verifier over what it WROTE and
      refuses to ship a bundle that fails its own gate.

### ✅ SHIPPED — and the gate bit its own author first

First spec-mode rows (strip ON, floor ON) in `bench/results/1-*-fidelis-v0.json`:
easy/6-docs, compiler `qwen2.5-coder:7b`, reader `qwen3.5:4b` pinned by digest,
`--compress-to 0.20`, budget 4096.

| seed | accuracy | coverage | content_compression | fidelity | citation_integrity |
|---|---|---|---|---|---|
| deadbeef | 0.136 | 0.27 | 0.190 | 0.77 | **1.0** |
| cafebabe | 0.217 | 0.36 | 0.175 | 1.36 | **1.0** |
| f1de1157 | 0.125 | 0.45 | 0.191 | 0.65 | **1.0** |

* **30/30 proposed claims located at exact byte spans** across all seeds — 0
  discards, 0 requotes needed. `qwen2.5-coder:7b` copies quotes faithfully
  when asked plainly; the requote loop and the tokens tier are insurance, not
  the workhorse (tested with stub clients either way).
* **The first three runs were floor-REJECTED** (content 0.30–0.32 ≥ 0.25):
  the `bytes_per_claim` heuristic missed the scaffolding cost (index page,
  titles). The structural fix: the compiler now enforces its size target on
  the **written** bundle using the scorer's own ruler
  (`render_pages(read_pages(bundle))`), trimming longest-claim-first until it
  fits. A compiler calibrating against any other ruler will drift again. The
  gate rejecting its own reference compiler on day one is the system working
  — say so in the Week-6 posts.
* **Honest limits.** Accuracy 0.13–0.22: the 0.20 target at 4 KB corpus scale
  leaves room for only 5–6 claims against 22 planted facts, so most of the
  loss is now the TRIM's editorial policy, not extraction. v0 exists to make
  the number non-zero and give miners something to beat (docs/DESIGN.md);
  trim policy, extraction prompt, claim brevity and page structure are all
  open surface.
* **hard/20-docs, 3 seeds**
  ([`1-{deadbeef,cafebabe,f1de1157}-fidelis-v0-hard20.json`](./bench/results/)):
  **120/120 claims at exact byte spans, 0 discards, 0 trims needed** — the
  recalibrated budget landed at content 0.18 on its own at this scale,
  confirming the scaffolding tax the easy/6 regime exposed amortises away.

  | seed | accuracy | coverage | content | tokens | fidelity |
  |---|---|---|---|---|---|
  | deadbeef | 0.265 | 0.57 | 0.183 | 686 | 0.386 |
  | cafebabe | 0.226 | 0.57 | 0.184 | 705 | 0.321 |
  | f1de1157 | 0.307 | 0.52 | 0.182 | 679 | 0.452 |

  **Fidelity 0.386 ± 0.066/1k tokens vs a raw-corpus anchor of ~0.28**
  (the Week-2 hard sweep's control arm ran 0.985–0.994 accuracy at ~3,500
  tokens ≈ 0.281–0.282 fidelity on all three of its seeds; different seed
  set and question basis, so an anchor, not a leaderboard row). The worst
  verified seed (0.321) clears the anchor. More right answers per token
  than handing the reader the corpus, with receipts — the sparkinfer-grammar
  sentence, now with a 3-seed measurement behind it. The gap between
  coverage (~0.55) and accuracy (~0.27) is the open Week-4+ question: the
  facts are in the bundle and the reader misses them — claim phrasing and
  question-fault classes (aliasing/multihop) are the suspects, and both are
  open miner surface.

**Design consequence held:** a claim that cannot quote its source is
never published. The gate is brutal on purpose. Ship fewer, harder claims.

---

## Week 4 — The board

The leaderboard needs opponents or it is a blog post.

- [ ] Score `atomicstrata/llm-wiki-compiler` (1,746★) — **run it ourselves.
      Score the unwilling; nobody's permission is required.**
- [ ] Score the OKF reference agent, and naive RAG as the floor.
- [~] **The retrieval floor is `grep`, and it is the kill-criterion.** Below
      naive RAG sits the tool people actually reach for: line-grep over the raw
      documents, no receipts, no model. The compiled bundle must beat it on
      **accuracy per token** — especially once the corpus grows past the
      context budget, the one regime where a compiler is supposed to earn its
      keep and grep starts to lose. If the bundle cannot beat `grep` there, the
      compiler thesis is wrong and the honest move is to say so. *Wired:
      `fidelis headtohead` / `make headtohead` — three arms (whole-file, grep,
      `--bundle`) on one frozen reader and one answerable question set, verdict
      `BUNDLE_BEATS_GREP` / `GREP_WINS`. Number owed before this box is checked.*
- [ ] Where a compiler emits no receipts, report `citation_integrity: n/a` and
      score coverage only — **and say so in the table**, rather than publishing
      a zero that looks rigged.
- [ ] `bench/leaderboard.md` + append-only `bench/results/*.json`.
- [ ] README leads with the table, sparkinfer-style.

**Ship the real corpus too** — 20–50 scraped public documents (RFCs, arXiv
abstracts, changelogs). Citation-integrity needs **zero gold labels** on real
prose, so this is nearly free and it proves the scorer isn't a synthetic toy.

---

## Week 5 — Make it minable

Nothing here is optional; this is the part that earns the emission share.

- [ ] `.github/CODEOWNERS` — `score/`, `gen/`, `.github/` are maintainer-only.
- [ ] Sensitive-paths guard workflow (sparkinfer's `AUTOMERGE_SENSITIVE`).
- [ ] Branch protection, **including admins**.
- [ ] **Auto-merge**: a PR to `compile/` or `corpora/` merges **iff the number
      goes up**, with no review comment from the maintainer.
- [ ] Graded labels `eval:XS`…`eval:XL` wired to `trustedLabelPipeline`, plus
      `eval:REJECT`. `defaultLabelMultiplier=0` — unlabeled work pays nothing.
- [ ] A **pre-PR command** a stranger runs locally to see their number before
      opening anything. CPU-only, minutes.
- [ ] **5–10 open issues with acceptance criteria and rough sizes.** You can
      enumerate Google's #140/#95/#151/#148 with total precision — port that
      precision into your own tracker.

---

## Week 6 — Register and post

- [ ] Register the repo on SN74.
- [ ] Post the roadmap Mango asked for — **as a number, not a plan.**
- [ ] Post the open-contribution correction (see below).

### The two posts

**The correction** (send this early — it is costing weight every day it stands):

> I said the core engine is better off not accepting open contribution, one
> message after you asked for a repo that improves perpetually. That was half
> an answer, and I led with the wrong half. The **submission surface** is open
> and machine-merged: a PR adds a compiler improvement or a corpus, CI scores
> it, it merges iff the number goes up, no review comment from me. The
> **scorer** stays maintainer-only — same as sparkinfer's `eval/` and
> `bench/scripts/`, same reason: a contributor edit to the scorer can never be
> trusted by the scorer.

**The roadmap post** — leads with the table, not the prose. See
`docs/DECISIONS.md` for the framings that survive contact and the five
arguments that do **not**.

---

## Later — only if the board discriminates

* More fault classes (temporal drift, poisoned sources, multi-hop facts) —
  each is a new scoring axis and a new wave of minable work.
* More source domains — each is a new corpus.
* Answer OKF issues #140 / #95 / #151 / #148 with running code. A reference
  implementation of a contested proposal is how outsiders capture a standard.

## Definition of done for a weight increase

The bar, in numbers. Anything less and the honest answer is that the category
argument was wrong:

- [ ] ≥3 compilers scored, **spread ≥20 points** across two independent seeds
- [ ] ≥5 externally auto-merged PRs with **zero maintainer comment**
- [ ] Published grader false-negative rate
- [ ] Scorer runs as a **required status check**; one-command third-party repro
      produces bit-identical output
