"""Tests for the mechanical grader (score/grade.py) and the fidelity denominator
(spec/tokens.py).

These two modules are the ones a sceptic will read first: the grader is the "no
LLM judge" claim in code, and the tokenizer is the denominator of the headline
number. Both are pure functions, so both are cheap to pin down exactly.
"""

from __future__ import annotations

import inspect
import random
import re

import pytest

from score import grade
from score.grade import (
    F1_CREDIT_FLOOR,
    UNKNOWN,
    exact_match,
    grade_all,
    grade_answer,
    normalise,
    numeric_match,
    token_f1,
)
from spec.tokens import count_tokens, tokenize, truncate_to_budget
from spec.types import Question


def q(qid: str, gold: tuple[str, ...], kind: str = "lookup") -> Question:
    return Question(qid=qid, text=f"question {qid}?", gold=gold, fact_id=f"f-{qid}", kind=kind)


# --------------------------------------------------------------------------
# normalise
# --------------------------------------------------------------------------


class TestNormalise:
    def test_lowercases(self):
        assert normalise("Gittensor SN74") == "gittensor sn74"

    def test_strips_articles(self):
        assert normalise("the emission share") == "emission share"
        assert normalise("A Subnet") == "subnet"
        assert normalise("an owner") == "owner"

    def test_does_not_strip_articles_inside_words(self):
        assert normalise("theory") == "theory"
        assert normalise("anchor") == "anchor"

    def test_strips_punctuation(self):
        assert normalise("SN74, the subnet -- yes!") == "sn74 subnet yes"

    def test_collapses_whitespace(self):
        assert normalise("  a\tlot\n\nof   space  ") == "lot of space"

    def test_the_answer_equals_answer(self):
        assert normalise("The Answer") == normalise("answer") == "answer"

    def test_keeps_decimal_point_inside_a_number(self):
        # "3.14" must not become "314" -- that would collide with a different fact.
        assert normalise("3.14") == "3.14"
        assert normalise("Pi is 3.14.") == "pi is 3.14"

    def test_removes_thousands_separators(self):
        assert normalise("1,000 TAO") == normalise("1000 tao") == "1000 tao"

    def test_nfkc_folds_compatibility_forms(self):
        assert normalise("ＳＮ７４") == "sn74"

    def test_empty(self):
        assert normalise("") == ""
        assert normalise("   ...   ") == ""

    def test_is_idempotent(self):
        for s in ["The Answer", "1,000 TAO", "3.14", "  a\tb  "]:
            assert normalise(normalise(s)) == normalise(s)


# --------------------------------------------------------------------------
# exact_match
# --------------------------------------------------------------------------


class TestExactMatch:
    def test_matches_after_normalisation(self):
        assert exact_match("The Answer", ("answer",))
        assert exact_match("answer.", ("The answer",))

    def test_rejects_different_answer(self):
        assert not exact_match("subnet 74", ("subnet 19",))

    def test_matches_any_gold_variant(self):
        gold = ("subnet 74", "SN74", "Gittensor")
        assert exact_match("sn74", gold)
        assert exact_match("gittensor", gold)
        assert not exact_match("sn19", gold)

    def test_empty_prediction_never_matches(self):
        assert not exact_match("", ("",))
        assert not exact_match("   ", ("anything",))

    def test_substring_is_not_an_exact_match(self):
        assert not exact_match("the emission share is 32%", ("32%",))


# --------------------------------------------------------------------------
# token_f1
# --------------------------------------------------------------------------


class TestTokenF1:
    def test_identical_is_one(self):
        assert token_f1("emission share", ("emission share",)) == 1.0

    def test_disjoint_is_zero(self):
        assert token_f1("emission share", ("block hash",)) == 0.0

    def test_partial_credit(self):
        # pred has 2 tokens, gold has 4, overlap 2 -> p=1.0, r=0.5, f1=2/3
        f1 = token_f1("emission share", ("graded emission share multiplier",))
        assert f1 == pytest.approx(2 / 3)
        assert 0.0 < f1 < 1.0

    def test_precision_penalises_padding(self):
        # Shotgunning tokens to hit the gold costs precision -- this is the whole
        # anti-gaming property of F1 and it must not regress.
        tight = token_f1("32%", ("32%",))
        padded = token_f1("32% or 19% or 4% or 1% or maybe 74%", ("32%",))
        assert padded < tight
        assert padded < F1_CREDIT_FLOOR

    def test_takes_max_over_gold_variants(self):
        gold = ("completely different", "emission share of the subnet")
        assert token_f1("emission share", gold) == pytest.approx(2 / 3)

    def test_empty_prediction_is_zero(self):
        assert token_f1("", ("answer",)) == 0.0
        assert token_f1("...", ("answer",)) == 0.0

    def test_empty_gold_variant_is_skipped_not_matched(self):
        assert token_f1("answer", ("", "answer")) == 1.0
        assert token_f1("answer", ("",)) == 0.0

    def test_is_bounded(self):
        for pred, gold in [
            ("a a a a", ("a",)),
            ("x", ("x x x x",)),
            ("one two three", ("three two one",)),
        ]:
            assert 0.0 <= token_f1(pred, gold) <= 1.0


# --------------------------------------------------------------------------
# numeric_match
# --------------------------------------------------------------------------


class TestNumericMatch:
    def test_not_applicable_returns_none(self):
        # None, not False: no gold variant is a number, so there is nothing to
        # compare and the caller must fall through to string matching.
        assert numeric_match("anything", ("emission share",)) is None

    def test_tolerance_accepts_float_noise(self):
        assert numeric_match("3.140000001", ("3.14",)) is True

    def test_tolerance_rejects_a_different_number(self):
        assert numeric_match("3.2", ("3.14",)) is False

    def test_default_tolerance_is_relative(self):
        assert numeric_match("1000000.0001", ("1000000",)) is True
        assert numeric_match("0.0000011", ("0.000001",)) is False

    def test_explicit_tolerance_is_honoured(self):
        assert numeric_match("3.2", ("3.14",), rel_tol=0.05) is True
        assert numeric_match("3.2", ("3.14",), rel_tol=1e-6) is False

    def test_number_embedded_in_prose(self):
        assert numeric_match("the emission share is 32 percent", ("32",)) is True

    def test_thousands_separator(self):
        assert numeric_match("1,000", ("1000",)) is True

    def test_no_number_in_prediction(self):
        assert numeric_match("many", ("42",)) is False
        assert numeric_match("", ("42",)) is False

    def test_zero(self):
        assert numeric_match("0", ("0",)) is True
        assert numeric_match("0.1", ("0",)) is False

    def test_negative_and_exponent(self):
        assert numeric_match("-5", ("-5",)) is True
        assert numeric_match("1e3", ("1000",)) is True

    def test_shotgun_of_numbers_does_not_brute_force_a_match(self):
        # A bundle can inject text into the reader's context. An answer that
        # enumerates every candidate must not win by exhaustion.
        shotgun = " ".join(str(i) for i in range(50))
        assert numeric_match(shotgun, ("42",)) is False

    def test_unknown_is_not_a_number(self):
        assert numeric_match(UNKNOWN, ("42",)) is False

    def test_a_number_inside_a_text_gold_is_not_a_numeric_question(self):
        # "1000 TAO" is a text answer that happens to contain a number: the unit
        # word carries meaning, so it is graded as text, not as a float.
        assert numeric_match("1000 RAO", ("1000 TAO",)) is None

    def test_digits_after_a_letter_are_read_as_a_number(self):
        assert numeric_match("SN74", ("74",)) is True


class TestNumericConflict:
    def test_wrong_number_kills_the_word_credit(self):
        assert grade_answer("2000 TAO", ("1000 TAO",)) == 0.0

    def test_right_number_wrong_unit_gets_partial_credit_not_full(self):
        score = grade_answer("1000 RAO", ("1000 TAO",))
        assert 0.0 < score < 1.0

    def test_conflict_only_filters_the_variants_that_state_a_number(self):
        # The numeric variant conflicts and pays nothing; the symbolic one still
        # scores, because it never made a numeric claim to contradict.
        assert grade_answer("pi", ("3.14", "pi")) == 1.0

    def test_no_numbers_anywhere_means_no_conflict(self):
        assert grade_answer("emission share", ("graded emission share multiplier",)) > 0.0


# --------------------------------------------------------------------------
# grade_answer -- precedence
# --------------------------------------------------------------------------


class TestGradeAnswer:
    def test_exact_match_scores_one(self):
        assert grade_answer("The Answer", ("answer",)) == 1.0

    def test_numeric_tolerance_scores_one(self):
        assert grade_answer("3.140000001", ("3.14",)) == 1.0

    def test_numerically_wrong_scores_zero(self):
        assert grade_answer("3.2", ("3.14",)) == 0.0

    def test_numeric_hit_beats_lexical_mismatch(self):
        # "32%" vs gold "32" -- exact match fails on the suffix, numeric saves it.
        assert grade_answer("32%", ("32",)) == 1.0

    def test_numeric_miss_falls_through_to_a_non_numeric_gold_variant(self):
        # gold carries both a numeric and a symbolic form; the symbolic answer is
        # correct and a numeric miss must NOT veto it.
        assert grade_answer("pi", ("3.14", "pi")) == 1.0

    def test_wrong_number_gets_no_partial_credit_for_the_words_around_it(self):
        # The number WAS the answer. "2000 TAO" is not 60% right.
        assert grade_answer("2000 TAO", ("1000 TAO",)) == 0.0

    def test_partial_credit_above_the_floor(self):
        score = grade_answer("emission share", ("graded emission share multiplier",))
        assert score == pytest.approx(2 / 3)
        assert score >= F1_CREDIT_FLOOR

    def test_no_credit_below_the_floor(self):
        score = grade_answer("share", ("the graded emission share multiplier table",))
        assert score == 0.0

    def test_floor_is_the_documented_constant(self):
        # If someone changes this, the published graderaudit FNR changes with it.
        assert F1_CREDIT_FLOOR == 0.5

    def test_bounded(self):
        for pred, gold in [
            ("answer", ("answer",)),
            ("nonsense", ("answer",)),
            ("emission share", ("emission share of subnet",)),
            ("", ("answer",)),
        ]:
            assert 0.0 <= grade_answer(pred, gold) <= 1.0

    def test_empty_prediction_scores_zero(self):
        assert grade_answer("", ("answer",)) == 0.0


# --------------------------------------------------------------------------
# UNKNOWN -- the abstention token
# --------------------------------------------------------------------------


class TestUnknown:
    def test_unknown_scores_zero(self):
        assert grade_answer(UNKNOWN, ("42",)) == 0.0
        assert grade_answer(UNKNOWN, ("emission share",)) == 0.0

    def test_unknown_never_f1_matches_a_gold_containing_the_word(self):
        # The dangerous case: gold mentions "unknown", so lexical overlap is 1.0.
        # Abstention is a protocol signal and is rejected before matching runs.
        assert token_f1(UNKNOWN, ("unknown",)) == 1.0  # the trap, lexically
        assert grade_answer(UNKNOWN, ("unknown",)) == 0.0  # the guard

    def test_unknown_is_case_and_punctuation_insensitive(self):
        for variant in ["UNKNOWN", "unknown", "Unknown.", "  UNKNOWN  "]:
            assert grade_answer(variant, ("42",)) == 0.0

    def test_abstention_and_silence_both_score_zero(self):
        questions = [q("q1", ("42",)), q("q2", ("42",))]
        acc, scores = grade_all({"q1": UNKNOWN}, questions)
        assert scores == {"q1": 0.0, "q2": 0.0}
        assert acc == 0.0


# --------------------------------------------------------------------------
# grade_all
# --------------------------------------------------------------------------


class TestGradeAll:
    def test_accuracy_and_per_question_scores(self):
        questions = [q("q1", ("42",)), q("q2", ("answer",)), q("q3", ("nope",))]
        preds = {"q1": "42", "q2": "The Answer", "q3": "wrong"}
        acc, scores = grade_all(preds, questions)
        assert scores == {"q1": 1.0, "q2": 1.0, "q3": 0.0}
        assert acc == pytest.approx(2 / 3)

    def test_missing_prediction_scores_zero(self):
        questions = [q("q1", ("42",)), q("q2", ("answer",))]
        acc, scores = grade_all({"q1": "42"}, questions)
        assert scores["q2"] == 0.0
        assert acc == 0.5

    def test_predictions_for_unknown_qids_are_ignored(self):
        questions = [q("q1", ("42",))]
        acc, scores = grade_all({"q1": "42", "q999": "42"}, questions)
        assert scores == {"q1": 1.0}
        assert acc == 1.0

    def test_empty_question_set(self):
        acc, scores = grade_all({}, [])
        assert acc == 0.0
        assert scores == {}

    def test_duplicate_qid_is_a_corpus_bug_not_a_silent_choice(self):
        with pytest.raises(ValueError):
            grade_all({}, [q("q1", ("a",)), q("q1", ("b",))])

    def test_order_independent(self):
        questions = [q(f"q{i}", (str(i),)) for i in range(20)]
        preds = {f"q{i}": str(i) if i % 3 else "wrong" for i in range(20)}

        acc_a, scores_a = grade_all(preds, questions)

        shuffled = list(questions)
        random.Random(74).shuffle(shuffled)
        shuffled_preds = dict(sorted(preds.items(), reverse=True))
        acc_b, scores_b = grade_all(shuffled_preds, shuffled)

        assert acc_a == acc_b  # bit-identical, not approx: float sum order is pinned
        assert scores_a == scores_b
        assert list(scores_a) == list(scores_b) == sorted(scores_a)

    def test_deterministic_across_runs(self):
        questions = [q(f"q{i}", (str(i), f"answer {i}")) for i in range(30)]
        preds = {f"q{i}": f"Answer {i}." for i in range(30)}
        first = grade_all(preds, questions)
        for _ in range(5):
            assert grade_all(preds, questions) == first

    def test_returned_scores_iterate_in_sorted_qid_order(self):
        questions = [q("q10", ("a",)), q("q2", ("a",)), q("q1", ("a",))]
        _, scores = grade_all({}, questions)
        assert list(scores) == ["q1", "q10", "q2"]


# --------------------------------------------------------------------------
# spec/tokens.py -- the denominator
# --------------------------------------------------------------------------


class TestTokens:
    def test_words_numbers_punctuation(self):
        assert tokenize("SN74 pays 32%, always.") == [
            "SN",
            "74",
            "pays",
            "32",
            "%",
            ",",
            "always",
            ".",
        ]

    def test_a_number_is_one_token(self):
        assert tokenize("3.14") == ["3.14"]
        assert tokenize("1,000") == ["1,000"]
        assert count_tokens("3.14") == 1

    def test_count_matches_tokenize(self):
        for s in ["", "one", "3.14 and 1,000 TAO!", "  ", "a-b-c", "日本語"]:
            assert count_tokens(s) == len(tokenize(s))

    def test_empty(self):
        assert tokenize("") == []
        assert count_tokens("") == 0

    def test_whitespace_is_free(self):
        assert count_tokens("a b") == count_tokens("a          b") == 2

    def test_truncate_cuts_on_a_token_boundary(self):
        text = "alpha beta gamma delta"
        assert truncate_to_budget(text, 2) == "alpha beta"
        assert count_tokens(truncate_to_budget(text, 2)) == 2

    def test_truncate_never_exceeds_budget(self):
        text = "the emission share is 3.14%, roughly, on subnet 74."
        for budget in range(0, count_tokens(text) + 3):
            assert count_tokens(truncate_to_budget(text, budget)) <= budget

    def test_truncate_returns_a_prefix(self):
        # Receipts index into raw bytes; a truncation that rewrites the text would
        # invalidate every offset downstream.
        text = "alpha beta gamma"
        for budget in range(0, 6):
            assert text.startswith(truncate_to_budget(text, budget))

    def test_truncate_under_budget_is_a_passthrough(self):
        text = "alpha beta \n"
        assert truncate_to_budget(text, 99) == text

    def test_truncate_zero_and_negative(self):
        assert truncate_to_budget("alpha", 0) == ""
        assert truncate_to_budget("alpha", -1) == ""

    def test_truncated_text_retokenises_identically(self):
        # The cut must not create a token that did not exist in the original.
        text = "value 3.14 and 1,000 TAO"
        full = tokenize(text)
        for budget in range(1, len(full) + 1):
            assert tokenize(truncate_to_budget(text, budget)) == full[:budget]

    def test_deterministic(self):
        text = "the emission share of SN74 is 32%"
        assert all(tokenize(text) == tokenize(text) for _ in range(3))


# --------------------------------------------------------------------------
# The house rule, asserted in code
# --------------------------------------------------------------------------


class TestNoJudgeInTheScoringPath:
    def test_grade_and_tokens_are_stdlib_only_and_offline(self):
        # CLAUDE.md: no LLM judge, no network, stdlib only. Cheap to assert, and it
        # fails loudly the day someone reaches for a model to settle a close call.
        import spec.tokens as tokens

        banned = re.compile(
            r"\b(?:requests|httpx|urllib|socket|openai|anthropic|ollama|torch|"
            r"transformers|numpy|nltk|sklearn|tiktoken)\b"
        )
        for mod in (grade, tokens):
            src = inspect.getsource(mod)
            imports = [
                ln
                for ln in src.splitlines()
                if ln.startswith("import ") or ln.startswith("from ")
            ]
            for line in imports:
                assert not banned.search(line), f"{mod.__name__}: {line}"

    def test_grading_calls_no_model(self):
        # If a judge is ever added, it will need a client, a socket or a subprocess.
        # None of those can appear while the grader is a pure function of two args.
        sig = inspect.signature(grade_answer)
        assert list(sig.parameters) == ["pred", "gold"]
