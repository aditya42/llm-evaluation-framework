import pytest
from llm_eval_framework.llm_judge import validate

R={"id":"a","rubric":{"criteria":[{"name":"quality","weight":1}],"passing_score":3}}
BASE={"scores":{"quality":3},"rationale":{"quality":"Adequate"}}

def test_grounded():
    result=validate(R,{**BASE,"claims":[{"claim":"API failed","verdict":"supported","evidence":"503"}]},"API returned 503")
    assert result["groundedness"]==1

def test_no_context():
    assert validate(R,{**BASE,"claims":[]},"")["groundedness"] is None

def test_invented_evidence():
    with pytest.raises(ValueError):
        validate(R,{**BASE,"claims":[{"claim":"API failed","verdict":"supported","evidence":"500"}]},"503")

def test_unsupported():
    assert validate(R,{**BASE,"claims":[{"claim":"Database failed","verdict":"unsupported","evidence":""}]},"503")["unsupported_claim_rate"]==1

# New negative and boundary tests

def test_empty_rationale_value_raises():
    result = {**BASE, "rationale": {"quality": ""}}
    with pytest.raises(ValueError, match="Missing criterion rationale"):
        validate(R, result, "context")

def test_whitespace_rationale_value_raises():
    result = {**BASE, "rationale": {"quality": "  "}}
    with pytest.raises(ValueError, match="Missing criterion rationale"):
        validate(R, result, "context")

def test_missing_rationale_key_raises():
    result = {**BASE, "rationale": {}}
    with pytest.raises(ValueError, match="Missing criterion rationale"):
        validate(R, result, "context")

def test_claims_not_list_raises():
    result = {**BASE, "claims": "not a list"}
    with pytest.raises(ValueError, match="Invalid claims"):
        validate(R, result, "some context")

def test_claims_with_context_empty_but_nonempty_claims_raises():
    result = {**BASE, "claims": [{"claim":"x", "verdict":"supported", "evidence":"x"}]}
    with pytest.raises(ValueError, match="Invalid claims"):
        validate(R, result, "")

def test_claim_missing_claim_field_raises():
    result = {**BASE, "claims": [{"verdict":"supported", "evidence":"some"}]}
    with pytest.raises(KeyError):
        validate(R, result, "some")  # KeyError if 'claim' missing

def test_claim_with_empty_claim_string_raises():
    result = {**BASE, "claims": [{"claim":"", "verdict":"supported", "evidence":"some"}]}
    with pytest.raises(ValueError, match="Invalid claim"):
        validate(R, result, "some")

def test_claim_with_whitespace_claim_string_raises():
    result = {**BASE, "claims": [{"claim":"  ", "verdict":"supported", "evidence":"some"}]}
    with pytest.raises(ValueError, match="Invalid claim"):
        validate(R, result, "some")

def test_claim_with_invalid_verdict_raises():
    result = {**BASE, "claims": [{"claim":"valid claim", "verdict":"invalid", "evidence":"some"}]}
    with pytest.raises(ValueError, match="Invalid claim"):
        validate(R, result, "some")

def test_claim_supported_with_empty_evidence_raises():
    result = {**BASE, "claims": [{"claim":"valid claim", "verdict":"supported", "evidence":""}]}
    with pytest.raises(ValueError, match="Evidence must be quoted from context"):
        validate(R, result, "some")

def test_claim_supported_with_whitespace_evidence_raises():
    result = {**BASE, "claims": [{"claim":"valid claim", "verdict":"supported", "evidence":"  "}]}
    with pytest.raises(ValueError, match="Evidence must be quoted from context"):
        validate(R, result, "some")

def test_claim_supported_with_evidence_not_in_context_raises():
    result = {**BASE, "claims": [{"claim":"valid claim", "verdict":"supported", "evidence":"not in context"}]}
    with pytest.raises(ValueError, match="Evidence must be quoted from context"):
        validate(R, result, "some context")

def test_claim_contradicted_with_evidence_not_in_context_raises():
    result = {**BASE, "claims": [{"claim":"valid claim", "verdict":"contradicted", "evidence":"not in context"}]}
    with pytest.raises(ValueError, match="Evidence must be quoted from context"):
        validate(R, result, "some context")

def test_claim_unsupported_with_any_evidence_is_allowed():
    result = {**BASE, "claims": [{"claim":"valid claim", "verdict":"unsupported", "evidence":"any evidence, even empty"}]}
    # Should not raise since unsupported verdict evidence check is skipped
    out = validate(R, result, "some context")
    assert out["claims"][0]["verdict"] == "unsupported"

def test_valid_claim_with_evidence_exactly_in_context():
    context = "The API returned a 503 error"
    claim = {"claim": "API failed", "verdict": "supported", "evidence": "503"}
    # '503' is substring in context
    result = {**BASE, "claims": [claim]}
    out = validate(R, result, context)
    assert out["claims"][0] == claim

def test_multiple_claims_varied_verdicts():
    context = "Database down and API 503 error"
    claims = [
        {"claim": "API failed", "verdict": "supported", "evidence": "503"},
        {"claim": "Database failed", "verdict": "unsupported", "evidence": "irrelevant"},
        {"claim": "Network slow", "verdict": "contradicted", "evidence": "Database down"}
    ]
    result = {**BASE, "claims": claims}
    out = validate(R, result, context)
    assert out["unsupported_claim_rate"] == 2/3
    assert out["groundedness"] == 1/3
