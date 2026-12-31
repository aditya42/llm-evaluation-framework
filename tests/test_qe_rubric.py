import pytest
import math
from llm_eval_framework.qe_rubric import score, compare, evaluate

R = dict(id="a", category="debugging", difficulty="easy", risk="LOW", failure_category="timing", rubric=dict(criteria=[dict(name="a",weight=.75),dict(name="b",weight=.25)],passing_score=3))
GOOD = [dict(id="a",scores=dict(a=4,b=0))]
BAD = [dict(id="a",scores=dict(a=2,b=0))]


def test_weighted():
    assert score(R, GOOD[0]["scores"]) == 3

def test_regression():
    assert compare([R], GOOD, GOOD)["passed"]
    assert not compare([R], GOOD, BAD)["passed"]

@pytest.mark.parametrize("scores",[{"a":4},{"a":5,"b":0},{"a":float("nan"),"b":0}])
def test_invalid(scores):
    with pytest.raises(ValueError):
        score(R,scores)

def test_missing():
    with pytest.raises(ValueError):
        compare([R],GOOD,[])

# --- New regression tests ---

def test_score_at_passing_threshold():
    # Score exactly equals passing_score
    rubric = dict(id="r1", category="cat", difficulty="easy", risk="LOW", failure_category="none",
                  rubric=dict(criteria=[dict(name="a", weight=0.5), dict(name="b", weight=0.5)], passing_score=2.5))
    scores = {"a":3.0, "b":2.0}  # weighted sum = 2.5 exactly
    result = score(rubric, scores)
    assert math.isclose(result, 2.5), f"Expected 2.5, got {result}"


def test_score_zero_and_max():
    rubric = dict(id="r2", category="cat", difficulty="hard", risk="HIGH", failure_category="none",
                  rubric=dict(criteria=[dict(name="a", weight=1.0)], passing_score=0))
    # 0 score
    scores_zero = {"a": 0}
    assert score(rubric, scores_zero) == 0
    # max score 4
    scores_max = {"a": 4}
    assert score(rubric, scores_max) == 4


def test_duplicate_criteria_names_raises():
    rubric = dict(id="r3", category="cat", difficulty="easy", risk="LOW", failure_category="none",
                  rubric=dict(criteria=[dict(name="a", weight=0.5), dict(name="a", weight=0.5)], passing_score=2))
    scores = {"a": 3}
    with pytest.raises(ValueError):
        score(rubric, scores)


def test_partial_rubric_criteria_coverage_errors():
    rubric = dict(id="r4", category="cat", difficulty="easy", risk="MEDIUM", failure_category="none",
                  rubric=dict(criteria=[dict(name="a", weight=0.6), dict(name="b", weight=0.4)], passing_score=2))
    scores_missing = {"a": 3}  # missing b
    with pytest.raises(ValueError):
        score(rubric, scores_missing)

    scores_extra = {"a": 3, "b": 2, "c": 1}  # extra c
    with pytest.raises(ValueError):
        score(rubric, scores_extra)


def test_evaluate_consistency_for_grouped_results():
    # Multiple records with different fields to verify grouping averages and counts
    records = [
        dict(id="1", category="cat1", difficulty="easy", risk="LOW", failure_category="none",
             rubric=dict(criteria=[dict(name="a",weight=1.0)], passing_score=2)),
        dict(id="2", category="cat1", difficulty="hard", risk="HIGH", failure_category="timing",
             rubric=dict(criteria=[dict(name="a",weight=1.0)], passing_score=2))
    ]
    judgments = [
        dict(id="1", scores={"a": 3}),
        dict(id="2", scores={"a": 1}),
    ]
    result = evaluate(records, judgments)
    # Check overall structure
    assert "overall" in result and "groups" in result and "cases" in result
    overall = result["overall"]
    assert math.isclose(overall["mean_score"], 2)  # mean of 3 and 1
    assert math.isclose(overall["pass_rate"], 0.5)  # one passes threshold 2
    # Group keys include category and difficulty
    groups = result["groups"]
    assert "category:cat1" in groups
    # Check that count matches
    assert groups["category:cat1"]["count"] == 2


def test_compare_group_regressions_and_passed_consistency():
    record = dict(id="r1", category="cat", difficulty="easy", risk="LOW", failure_category="none",
                  rubric=dict(criteria=[dict(name="a",weight=1.0)], passing_score=3))
    baseline = [dict(id="r1", scores={"a": 4})]
    candidate_good = [dict(id="r1", scores={"a": 4})]
    candidate_bad = [dict(id="r1", scores={"a": 2})]

    # No regressions, should pass
    res_good = compare([record], baseline, candidate_good, max_drop=0.5)
    assert res_good["passed"]
    assert not res_good["category_regressions"]

    # Regression present, should fail
    res_bad = compare([record], baseline, candidate_bad, max_drop=0.5)
    assert not res_bad["passed"]
    assert "category:cat" in res_bad["category_regressions"]
