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
