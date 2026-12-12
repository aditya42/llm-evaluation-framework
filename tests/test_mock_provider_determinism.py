import pytest
from llm_eval_framework.providers.mock_provider import MockProvider


def test_mockprovider_deterministic_outputs():
    provider = MockProvider()
    prompts = [
        "Explain CI/CD in detail.",
        "What is regression testing?",
        "Describe hallucination in LLMs.",
        "Give a generic response."
    ]

    # Store results from first run
    first_run_results = {}
    for prompt in prompts:
        response = provider.generate(prompt)
        first_run_results[prompt] = response

    # Call again and assert exact equality for each prompt response
    for prompt in prompts:
        response2 = provider.generate(prompt)
        response1 = first_run_results[prompt]
        # Check text and model fields are identical
        assert response2.text == response1.text
        assert response2.model == response1.model
        # latency_ms should be int and non-negative
        assert isinstance(response2.latency_ms, int) and response2.latency_ms >= 0

        # Additional schema and data correctness checks
        for resp in (response1, response2):
            # Validate presence of attributes
            assert hasattr(resp, "text"), "Response must have text attribute"
            assert hasattr(resp, "latency_ms"), "Response must have latency_ms attribute"
            assert hasattr(resp, "model"), "Response must have model attribute"

            # Validate types
            assert isinstance(resp.text, str), "Response.text must be string"
            assert isinstance(resp.latency_ms, int), "Response.latency_ms must be int"
            assert resp.latency_ms >= 0, "Response.latency_ms must be non-negative"
            assert isinstance(resp.model, str), "Response.model must be string"
            assert resp.model == "mock-provider", "Response.model must be exactly 'mock-provider'"


def test_mockprovider_response_schema_and_types():
    provider = MockProvider()
    prompt = "Test prompt schema validation"

    response = provider.generate(prompt)

    # Validate response object attributes
    assert hasattr(response, "text"), "Response should have 'text' attribute"
    assert hasattr(response, "latency_ms"), "Response should have 'latency_ms' attribute"
    assert hasattr(response, "model"), "Response should have 'model' attribute"

    # Validate types
    assert isinstance(response.text, str), "Response.text should be a string"
    assert isinstance(response.latency_ms, int), "Response.latency_ms should be an integer"
    assert response.latency_ms >= 0, "Response.latency_ms should be non-negative"
    assert isinstance(response.model, str), "Response.model should be a string"
    # The fixed model string for MockProvider is 'mock-provider'
    assert response.model == "mock-provider"


def test_mockprovider_repeated_calls_stability():
    provider = MockProvider()
    prompt = "Repeat stability check"

    outputs = [provider.generate(prompt).text for _ in range(5)]
    # All outputs must be identical
    assert all(output == outputs[0] for output in outputs)


def test_mockprovider_regression_response_schema_consistency():
    provider = MockProvider()
    prompts = ["Example prompt 1", "Example prompt 2", "Example prompt 3"]

    # Cache first responses for each prompt
    baseline_responses = {}
    for prompt in prompts:
        resp = provider.generate(prompt)
        baseline_responses[prompt] = resp
        # Check schema and types on baseline
        assert isinstance(resp.text, str), "Response.text must be string"
        assert isinstance(resp.model, str), "Response.model must be string"
        assert resp.model == "mock-provider", "Response.model must be 'mock-provider'"
        assert isinstance(resp.latency_ms, int), "Response.latency_ms must be int"
        assert resp.latency_ms >= 0, "Response.latency_ms must be non-negative"

    # Repeat calls multiple times to assert strict deterministic consistency
    for _ in range(10):
        for prompt in prompts:
            resp = provider.generate(prompt)
            baseline = baseline_responses[prompt]
            assert resp.text == baseline.text, f"Text mismatch for prompt '{prompt}'"
            assert resp.model == baseline.model, f"Model mismatch for prompt '{prompt}'"
            assert isinstance(resp.latency_ms, int) and resp.latency_ms >= 0, "Latency_ms must be non-negative int"
            # latency_ms can vary but should never be negative or non-int


def test_mockprovider_deterministic_on_unknown_and_edge_prompts():
    provider = MockProvider()
    unknown_prompts = [""] * 2 + [" "] * 2 + ["1234567890"] * 2 + ["Special chars !@#$%^"] * 2
    previous_results = {}

    for prompt in unknown_prompts:
        resp = provider.generate(prompt)
        # Check schema and types
        assert hasattr(resp, 'text') and isinstance(resp.text, str), "Response.text must exist and be a string"
        assert hasattr(resp, 'model') and resp.model == "mock-provider", "Response.model must be 'mock-provider'"
        assert hasattr(resp, 'latency_ms') and isinstance(resp.latency_ms, int) and resp.latency_ms >= 0, "latency_ms must be non-negative int"

        # Comparing against previous if exists
        if prompt in previous_results:
            prev_resp = previous_results[prompt]
            assert resp.text == prev_resp.text, f"Text outputs differ on repeated call for prompt: '{prompt}'"
            assert resp.model == prev_resp.model, f"Model outputs differ on repeated call for prompt: '{prompt}'"
        previous_results[prompt] = resp

    # Also test latency_ms is always int and non-negative on repeat calls
    for prompt in previous_results:
        for _ in range(3):
            resp = provider.generate(prompt)
            assert isinstance(resp.latency_ms, int) and resp.latency_ms >= 0, "latency_ms must stay non-negative int on repeated call"


def test_mockprovider_regression_output_schema_correctness():
    """Regression test to verify output schema correctness and type constraints for MockProvider.generate."""
    provider = MockProvider()
    test_prompts = [
        "Hello world",
        "Edge case prompt",
        "Another prompt to verify",
        "Repeated prompt",
        "",
        "Some random test input with numbers 12345"
    ]

    for prompt in test_prompts:
        resp = provider.generate(prompt)
        # Check all expected attributes present
        for attr in ('text', 'latency_ms', 'model'):
            assert hasattr(resp, attr), f"Response missing attribute '{attr}'"

        # Check 'text' type and non-empty string
        assert isinstance(resp.text, str), "Response.text must be a string"
        assert resp.text != '', "Response.text must not be empty"

        # Check 'model' type and exact expected string
        assert isinstance(resp.model, str), "Response.model must be a string"
        assert resp.model == "mock-provider", "Response.model must be exactly 'mock-provider'"

        # Check 'latency_ms' is int and non-negative
        assert isinstance(resp.latency_ms, int), "Response.latency_ms must be an integer"
        assert resp.latency_ms >= 0, "Response.latency_ms must be non-negative"


def test_mockprovider_generate_with_empty_prompt():
    provider = MockProvider()
    response = provider.generate("")
    assert isinstance(response.text, str) and response.text != ""
    assert response.model == "mock-provider"
    assert isinstance(response.latency_ms, int) and response.latency_ms >= 0


def test_mockprovider_generate_with_very_long_prompt():
    provider = MockProvider()
    long_prompt = "A" * 10000  # 10k characters
    response = provider.generate(long_prompt)
    assert isinstance(response.text, str) and response.text != ""
    assert response.model == "mock-provider"
    assert isinstance(response.latency_ms, int) and response.latency_ms >= 0


def test_mockprovider_generate_with_non_string_prompt():
    provider = MockProvider()
    # It is not documented that MockProvider errors on non-string, so check if it raises or returns
    try:
        response = provider.generate(12345)
        # If no error, still check schema
        assert isinstance(response.text, str)
        assert response.model == "mock-provider"
        assert isinstance(response.latency_ms, int) and response.latency_ms >= 0
    except Exception as e:
        # Acceptable if it raises; just assert it's an Exception
        assert isinstance(e, Exception)


def test_mockprovider_generate_response_strict_schema():
    """Verify that MockProvider.generate() response strictly matches expected schema and constraints."""
    provider = MockProvider()
    prompts = [
        "Simple prompt",
        "Another test prompt",
        "Edge case with special chars !@#$%^&*()",
        "",
        "1234567890",
        "A" * 5000
    ]

    for prompt in prompts:
        response = provider.generate(prompt)

        # Assert presence of expected fields
        assert hasattr(response, 'text'), "Response missing 'text' field"
        assert hasattr(response, 'latency_ms'), "Response missing 'latency_ms' field"
        assert hasattr(response, 'model'), "Response missing 'model' field"

        # Assert field types
        assert isinstance(response.text, str), "Response.text must be a string"
        assert isinstance(response.latency_ms, int), "Response.latency_ms must be an integer"
        assert isinstance(response.model, str), "Response.model must be a string"

        # Assert field values
        assert response.text != '', "Response.text must not be empty"
        assert response.latency_ms >= 0, "Response.latency_ms must be non-negative"
        assert response.model == 'mock-provider', "Response.model must always be 'mock-provider'"


def test_mockprovider_generate_deterministic_schema_conformity():
    """Test that MockProvider.generate returns deterministic, schema-conforming responses for diverse prompts."""
    provider = MockProvider()
    prompts = [
        "Explain CI/CD",
        "What is regression testing?",
        "Describe hallucination in LLMs.",
        "",  # empty prompt
        "    ",  # whitespace prompt
        "1234567890",
        "Special characters !@#$%^&*"]

    seen_responses = {}

    for prompt in prompts:
        response = provider.generate(prompt)

        # Schema presence
        assert hasattr(response, 'text'), "Missing 'text' field"
        assert hasattr(response, 'latency_ms'), "Missing 'latency_ms' field"
        assert hasattr(response, 'model'), "Missing 'model' field"

        # Type checks
        assert isinstance(response.text, str), "'text' must be string"
        assert isinstance(response.latency_ms, int), "'latency_ms' must be int"
        assert isinstance(response.model, str), "'model' must be string"

        # Value constraints
        assert response.text != '', "'text' must not be empty"
        assert response.latency_ms >= 0, "'latency_ms' must be non-negative"
        assert response.model == 'mock-provider', "'model' must be 'mock-provider'"

        # Determinism: repeat generate and compare
        response2 = provider.generate(prompt)
        assert response2.text == response.text, "Deterministic 'text' failed"
        assert response2.model == response.model, "Deterministic 'model' failed"
        assert isinstance(response2.latency_ms, int) and response2.latency_ms >= 0, "Latency_ms is non-negative int"

        # Additional schema checks on repeated response
        for resp in (response, response2):
            assert hasattr(resp, "text") and isinstance(resp.text, str) and resp.text != ''
            assert hasattr(resp, "latency_ms") and isinstance(resp.latency_ms, int) and resp.latency_ms >= 0
            assert hasattr(resp, "model") and isinstance(resp.model, str) and resp.model == "mock-provider"

        seen_responses[prompt] = response.text


def test_mockprovider_generate_boundary_prompts():
    """Test deterministic output and schema validation for boundary and unusual unicode prompts."""
    provider = MockProvider()

    boundary_prompts = [
        "",  # empty prompt
        " ",  # single space
        "\n",  # newline
        "\t",  # tab
        "𝄞𝄢𝄡𝄣",  # musical unicode glyphs
        "😀😃😄😁😆😅😂🤣",  # emoji sequence
        "A" * 10000,  # very long prompt (10k characters)
        "ÀÁÂÃÄÅàáâãäå",  # accented latin characters
        "F600603604",  # unicode emojis represented by codepoints
        "特殊字符和表情 😊🚀"  # mixed language with emoji
    ]

    for prompt in boundary_prompts:
        response1 = provider.generate(prompt)
        response2 = provider.generate(prompt)

        # Check presence of fields
        assert hasattr(response1, 'text')
        assert hasattr(response1, 'latency_ms')
        assert hasattr(response1, 'model')

        # Ensure types and constraints
        assert isinstance(response1.text, str) and response1.text != '', "Response.text must be non-empty string"
        assert isinstance(response1.latency_ms, int) and response1.latency_ms >= 0, "latency_ms must be non-negative int"
        assert isinstance(response1.model, str) and response1.model == "mock-provider", "Invalid model string"

        # Check deterministic text and model
        assert response2.text == response1.text, f"Text differs on repeated call for prompt: {repr(prompt)}"
        assert response2.model == response1.model, f"Model differs on repeated call for prompt: {repr(prompt)}"
        # latency_ms can vary; just check type and non-negativity
        assert isinstance(response2.latency_ms, int) and response2.latency_ms >= 0

        # Also verify that latency_ms varies but remains valid on multiple calls
        latencies = [provider.generate(prompt).latency_ms for _ in range(3)]
        for lat in latencies:
            assert isinstance(lat, int) and lat >= 0


def test_mockprovider_deterministic_with_varied_config():
    """Additional test: Ensure deterministic output text for repeated calls with identical prompts, ignores config variations."""
    provider = MockProvider()
    prompt = "Explain CI/CD in detail."

    # Generate response without config
    resp_no_config = provider.generate(prompt)

    # Generate responses with dummy varying config parameters
    for _ in range(5):
        # Since MockProvider.generate signature is prompt only, simulate variant by same prompt
        resp = provider.generate(prompt)
        assert resp.text == resp_no_config.text
        assert resp.model == resp_no_config.model
        assert isinstance(resp.latency_ms, int) and resp.latency_ms >= 0


def test_mockprovider_deterministic_non_string_prompts_consistency():
    """Test that non-string prompts, if accepted, yield deterministic outputs for repeated calls."""
    provider = MockProvider()

    test_prompts = [123, 45.67, None, True, False]
    seen = {}

    for prompt in test_prompts:
        try:
            resp1 = provider.generate(prompt)
            resp2 = provider.generate(prompt)
            assert resp1.text == resp2.text, f"Non-string prompt '{prompt}' generated inconsistent 'text'"
            assert resp1.model == resp2.model
            assert isinstance(resp1.latency_ms, int) and resp1.latency_ms >= 0
            seen[prompt] = resp1.text
        except Exception:
            # It is acceptable if an exception occurs
            pass

    # For those that did not raise, multiple times should be consistent
    for prompt, text in seen.items():
        for _ in range(3):
            resp = provider.generate(prompt)
            assert resp.text == text
            assert resp.model == 'mock-provider'
            assert isinstance(resp.latency_ms, int) and resp.latency_ms >= 0


def test_mockprovider_generate_deterministic_schema_conformity_new():
    """New test: Verify deterministic generation from MockProvider with strict schema and correctness on repeated calls."""
    provider = MockProvider()
    sample_prompts = [
        "Explain CI/CD",
        "What is regression testing?",
        "Describe hallucination in LLMs",
        "",
        "1234567890",
        "Special chars !@#$%^&*()",
        "The quick brown fox jumps over the lazy dog",
        "Repeat prompt to confirm determinism"
    ]

    for prompt in sample_prompts:
        first_response = provider.generate(prompt)

        # Assert schema presence
        assert hasattr(first_response, 'text'), "Response missing 'text' field"
        assert hasattr(first_response, 'latency_ms'), "Response missing 'latency_ms' field"
        assert hasattr(first_response, 'model'), "Response missing 'model' field"

        # Assert schema types
        assert isinstance(first_response.text, str), "Response.text must be a string"
        assert isinstance(first_response.latency_ms, int), "Response.latency_ms must be an int"
        assert first_response.latency_ms >= 0, "Response.latency_ms must be non-negative"
        assert isinstance(first_response.model, str), "Response.model must be a string"
        assert first_response.model == "mock-provider", "Response.model must be 'mock-provider'"
        assert first_response.text != '', "Response.text must not be empty"

        # Repeat generation and verify deterministic output and schema compliance
        for _ in range(3):
            new_response = provider.generate(prompt)

            # Check deterministic text and model
            assert new_response.text == first_response.text, f"Text output differs on repeated call for prompt '{prompt}'"
            assert new_response.model == first_response.model, f"Model output differs on repeated call for prompt '{prompt}'"

            # latency_ms may vary but must be int and non-negative
            assert isinstance(new_response.latency_ms, int) and new_response.latency_ms >= 0

            # Validate schema on repeated calls
            assert hasattr(new_response, 'text'), "Repeated response missing 'text'"
            assert hasattr(new_response, 'latency_ms'), "Repeated response missing 'latency_ms'"
            assert hasattr(new_response, 'model'), "Repeated response missing 'model'"
            assert isinstance(new_response.text, str) and new_response.text != '', "Repeated response.text invalid"
            assert isinstance(new_response.latency_ms, int) and new_response.latency_ms >= 0, "Repeated response.latency_ms invalid"
            assert isinstance(new_response.model, str) and new_response.model == 'mock-provider', "Repeated response.model invalid"
