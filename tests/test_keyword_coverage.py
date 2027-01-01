from llm_eval_framework.evaluators.keyword_coverage import KeywordCoverageEvaluator


def test_keyword_coverage_passes_when_required_keywords_are_present():
    evaluator = KeywordCoverageEvaluator(min_score=0.5)
    result = evaluator.evaluate(
        expected="",
        actual="Regression testing validates existing functionality after changes.",
        metadata={"required_keywords": ["regression", "existing functionality"]},
    )
    assert result.passed is True
    assert result.score == 1.0


def test_keyword_coverage_fails_when_score_is_below_threshold():
    evaluator = KeywordCoverageEvaluator(min_score=0.8)
    result = evaluator.evaluate(
        expected="",
        actual="Regression testing validates old features.",
        metadata={"required_keywords": ["regression", "existing functionality", "after changes"]},
    )
    assert result.passed is False


def test_keyword_coverage_passes_with_empty_required_keywords():
    evaluator = KeywordCoverageEvaluator()
    result = evaluator.evaluate(
        expected="",
        actual="Any text here since no keywords are required.",
        metadata={"required_keywords": []},
    )
    assert result.passed is True
    assert result.score == 1.0
    assert result.details.get("reason") == "No keywords required"


def test_keyword_coverage_passes_exactly_at_min_score():
    # Setup keywords and actual text to produce score at min_score boundary
    keywords = ["alpha", "beta", "gamma", "delta"]
    actual = "This text includes alpha and beta but not others."
    min_score = 0.5  # 2 out of 4 keywords present
    evaluator = KeywordCoverageEvaluator(min_score=min_score)
    result = evaluator.evaluate(
        expected="",
        actual=actual,
        metadata={"required_keywords": keywords},
    )
    expected_score = 2 / 4
    assert result.score == expected_score
    assert result.passed is True
    assert set(result.details["matched_keywords"]) == {"alpha", "beta"}
    assert result.details["min_score"] == min_score


def test_keyword_coverage_case_sensitivity():
    keywords = ["Test", "Case", "Sensitive"]
    actual_text_lower = "this is a test case sensitive check"
    actual_text_mixed = "This is a Test Case Sensitive Check"

    # evaluator with case_sensitive=False should match all regardless of case
    evaluator_insensitive = KeywordCoverageEvaluator(min_score=1.0, case_sensitive=False)
    result_insensitive_lower = evaluator_insensitive.evaluate(
        expected="",
        actual=actual_text_lower,
        metadata={"required_keywords": keywords},
    )
    result_insensitive_mixed = evaluator_insensitive.evaluate(
        expected="",
        actual=actual_text_mixed,
        metadata={"required_keywords": keywords},
    )
    assert result_insensitive_lower.score == 1.0
    assert result_insensitive_lower.passed
    assert set(result_insensitive_lower.details["matched_keywords"]) == {kw.lower() for kw in keywords}

    # evaluator with case_sensitive=True should only match exact case
    evaluator_sensitive = KeywordCoverageEvaluator(min_score=1.0, case_sensitive=True)
    # actual text missing exact case of "Sensitive"
    actual_text_wrong_case = "This is a Test Case sensitive check"
    result_sensitive_partial = evaluator_sensitive.evaluate(
        expected="",
        actual=actual_text_wrong_case,
        metadata={"required_keywords": keywords},
    )
    # Should only match "Test" and "Case" exactly, not "Sensitive"
    assert not result_sensitive_partial.passed
    assert result_sensitive_partial.score == 2 / 3
    assert set(result_sensitive_partial.details["matched_keywords"]) == {"Test", "Case"}

    # actual text with exact case matches all
    result_sensitive_full = evaluator_sensitive.evaluate(
        expected="",
        actual=actual_text_mixed,
        metadata={"required_keywords": keywords},
    )
    assert result_sensitive_full.passed
    assert result_sensitive_full.score == 1.0
    assert set(result_sensitive_full.details["matched_keywords"]) == set(keywords)


def test_keyword_coverage_partial_matching_edge_cases():
    # Overlapping keywords
    keywords = ["test", "testing", "tested"]
    actual = "This is a testing scenario where tests were conducted and tested properly."

    evaluator = KeywordCoverageEvaluator(min_score=1.0, case_sensitive=False)
    result = evaluator.evaluate(
        expected="",
        actual=actual,
        metadata={"required_keywords": keywords},
    )
    # All keywords present as substrings
    assert result.passed
    assert result.score == 1.0
    matched_set = set(result.details["matched_keywords"])
    assert matched_set == set(k.lower() for k in keywords)

    # Partial match: missing one keyword
    keywords = ["test", "unique"]
    result = evaluator.evaluate(
        expected="",
        actual=actual,
        metadata={"required_keywords": keywords},
    )
    assert not result.passed
    assert result.score == 0.5
    assert set(result.details["matched_keywords"]) == {"test"}


def test_keyword_coverage_at_min_score_boundary_pass():
    # Keywords: 3 total, 2 present in actual, min_score=0.66
    keywords = ["key1", "key2", "key3"]
    actual = "This contains key1 and key2 but no third key."
    min_score = 2 / 3
    evaluator = KeywordCoverageEvaluator(min_score=min_score, case_sensitive=False)
    result = evaluator.evaluate(
        expected="",
        actual=actual,
        metadata={"required_keywords": keywords},
    )
    expected_score = 2 / 3
    assert result.score == expected_score
    assert result.passed is True
    assert set(result.details["matched_keywords"]) == {"key1", "key2"}
    assert result.details["min_score"] == min_score


def test_keyword_coverage_below_min_score_fails():
    # Keywords: 4 total, 2 present, min_score=0.6
    keywords = ["alpha", "beta", "gamma", "delta"]
    actual = "This text includes alpha and beta but not others."
    min_score = 0.6  # 2/4=0.5 < 0.6 should fail
    evaluator = KeywordCoverageEvaluator(min_score=min_score)
    result = evaluator.evaluate(
        expected="",
        actual=actual,
        metadata={"required_keywords": keywords},
    )
    expected_score = 2 / 4
    assert result.score == expected_score
    assert result.passed is False
    assert set(result.details["matched_keywords"]) == {"alpha", "beta"}
    assert result.details["min_score"] == min_score


def test_keyword_coverage_handles_none_required_keywords():
    evaluator = KeywordCoverageEvaluator()
    # None value for required_keywords should be handled gracefully as empty list
    result_none = evaluator.evaluate(expected="", actual="Any text", metadata={"required_keywords": None})
    assert result_none.passed is True
    assert result_none.score == 1.0
    assert result_none.details.get("reason") == "No keywords required"
