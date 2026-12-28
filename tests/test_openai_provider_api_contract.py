import pytest
from unittest.mock import patch, MagicMock

from llm_eval_framework.providers.openai_provider import OpenAIProvider


@patch("llm_eval_framework.providers.openai_provider.OpenAI")
def test_generate_successful_call(mock_openai):
    # Setup the mock OpenAI client and its response
    mock_client = MagicMock()
    mock_openai.return_value = mock_client
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "Test response"
    mock_client.chat.completions.create.return_value = mock_response

    provider = OpenAIProvider()
    prompt = "Hello world"
    response = provider.generate(prompt)

    # Assert that the client's chat.completions.create was called with expected args
    mock_client.chat.completions.create.assert_called_once()
    call_args, call_kwargs = mock_client.chat.completions.create.call_args
    assert call_kwargs["model"] == provider.model
    messages = call_kwargs["messages"]
    assert isinstance(messages, list)
    assert messages[0]["role"] == "user"
    assert messages[0]["content"] == prompt
    assert call_kwargs["temperature"] == 0

    # Assert the returned response fields
    assert hasattr(response, "text")
    assert response.text == "Test response"
    assert response.model == provider.model
    assert isinstance(response.latency_ms, int)


@patch("llm_eval_framework.providers.openai_provider.OpenAI")
def test_generate_with_empty_string_prompt(mock_openai):
    mock_client = MagicMock()
    mock_openai.return_value = mock_client
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "Empty prompt response"
    mock_client.chat.completions.create.return_value = mock_response

    provider = OpenAIProvider()
    prompt = ""
    response = provider.generate(prompt)

    # Confirm the call used the empty prompt string
    mock_client.chat.completions.create.assert_called_once()
    call_kwargs = mock_client.chat.completions.create.call_args[1]
    messages = call_kwargs["messages"]
    assert messages[0]["content"] == prompt
    assert response.text == "Empty prompt response"


@patch("llm_eval_framework.providers.openai_provider.OpenAI")
def test_generate_with_whitespace_only_prompt_passes(mock_openai):
    # Test that whitespace only prompt strings are passed through correctly
    mock_client = MagicMock()
    mock_openai.return_value = mock_client
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "Whitespace prompt response"
    mock_client.chat.completions.create.return_value = mock_response

    provider = OpenAIProvider()
    prompt = "   \t\n  "
    response = provider.generate(prompt)

    mock_client.chat.completions.create.assert_called_once()
    call_kwargs = mock_client.chat.completions.create.call_args[1]
    messages = call_kwargs["messages"]
    assert messages[0]["content"] == prompt
    assert response.text == "Whitespace prompt response"


@patch("llm_eval_framework.providers.openai_provider.OpenAI")
def test_generate_with_none_prompt_raises_type_error(mock_openai):
    mock_client = MagicMock()
    mock_openai.return_value = mock_client
    # SDK raises TypeError if prompt is None
    mock_client.chat.completions.create.side_effect = TypeError("Prompt must be a string")

    provider = OpenAIProvider()
    prompt = None

    with pytest.raises(TypeError) as exc_info:
        provider.generate(prompt)
    assert "Prompt must be a string" in str(exc_info.value)


@patch("llm_eval_framework.providers.openai_provider.OpenAI")
def test_generate_with_non_string_prompt_types_raise_type_error(mock_openai):
    # Consolidated test for various non-string prompt types raising TypeError
    non_string_prompts = [12345, ["list", "not", "string"], {"key": "value"}, 3.1415, True]

    for prompt in non_string_prompts:
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        mock_client.chat.completions.create.side_effect = TypeError("Prompt must be a string")
        provider = OpenAIProvider()

        with pytest.raises(TypeError) as exc_info:
            provider.generate(prompt)
        assert "Prompt must be a string" in str(exc_info.value)


@patch("llm_eval_framework.providers.openai_provider.OpenAI")
def test_generate_with_very_large_prompt_passes(mock_openai):
    # Test handling of a very large prompt string, assuming provider accepts and passes it
    mock_client = MagicMock()
    mock_openai.return_value = mock_client
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "Large prompt response"
    mock_client.chat.completions.create.return_value = mock_response

    provider = OpenAIProvider()
    # Create a large prompt string of 100,000 characters
    prompt = "a" * 100_000
    response = provider.generate(prompt)

    mock_client.chat.completions.create.assert_called_once()
    call_kwargs = mock_client.chat.completions.create.call_args[1]
    messages = call_kwargs["messages"]
    assert messages[0]["content"] == prompt
    assert response.text == "Large prompt response"


@patch("llm_eval_framework.providers.openai_provider.OpenAI")
def test_generate_with_special_character_prompt(mock_openai):
    # Test prompts with special Unicode characters and symbols
    mock_client = MagicMock()
    mock_openai.return_value = mock_client
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "Special chars response"
    mock_client.chat.completions.create.return_value = mock_response

    provider = OpenAIProvider()
    prompt = "Here are some special characters: ñ, ü, 漢字, 😊, ©, ®"
    response = provider.generate(prompt)

    mock_client.chat.completions.create.assert_called_once()
    call_kwargs = mock_client.chat.completions.create.call_args[1]
    messages = call_kwargs["messages"]
    assert messages[0]["content"] == prompt
    assert response.text == "Special chars response"


@patch("llm_eval_framework.providers.openai_provider.OpenAI")
def test_generate_with_pii_containing_prompt(mock_openai):
    # Simulate a prompt containing PII, e.g., an email and phone number
    mock_client = MagicMock()
    mock_openai.return_value = mock_client
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "Response to PII prompt"
    mock_client.chat.completions.create.return_value = mock_response

    provider = OpenAIProvider()
    prompt = "User email: user@example.com, phone: +1-202-555-0191"
    response = provider.generate(prompt)

    # Assert the client call uses the prompt as is
    mock_client.chat.completions.create.assert_called_once()
    call_kwargs = mock_client.chat.completions.create.call_args[1]
    messages = call_kwargs["messages"]
    assert messages[0]["content"] == prompt

    # Assert response matches mocked
    assert response.text == "Response to PII prompt"
    assert response.model == provider.model
    assert isinstance(response.latency_ms, int)


@patch("llm_eval_framework.providers.openai_provider.OpenAI")
def test_generate_error_recovery_propagation(mock_openai):
    # Simulate an unexpected error during the API call to ensure proper error propagation
    mock_client = MagicMock()
    mock_openai.return_value = mock_client
    mock_client.chat.completions.create.side_effect = RuntimeError("Simulated API error for recovery test")

    provider = OpenAIProvider()
    prompt = "Test prompt for error recovery"

    with pytest.raises(RuntimeError) as exc_info:
        provider.generate(prompt)

    assert "Simulated API error for recovery test" in str(exc_info.value)


@patch("llm_eval_framework.providers.openai_provider.OpenAI")
def test_generate_invalid_response_missing_choices(mock_openai):
    # Response missing 'choices' attribute
    mock_client = MagicMock()
    mock_openai.return_value = mock_client

    mock_response = MagicMock()
    del mock_response.choices
    mock_client.chat.completions.create.return_value = mock_response

    provider = OpenAIProvider()
    prompt = "Test prompt"

    with pytest.raises(AttributeError):
        provider.generate(prompt)


@patch("llm_eval_framework.providers.openai_provider.OpenAI")
def test_generate_invalid_response_empty_choices(mock_openai):
    # Response with empty choices list
    mock_client = MagicMock()
    mock_openai.return_value = mock_client

    mock_response = MagicMock()
    mock_response.choices = []
    mock_client.chat.completions.create.return_value = mock_response

    provider = OpenAIProvider()
    prompt = "Test prompt"

    with pytest.raises(IndexError):
        provider.generate(prompt)


@patch("llm_eval_framework.providers.openai_provider.OpenAI")
def test_generate_invalid_response_missing_message_content(mock_openai):
    # Response choices[0] missing message or message.content
    mock_client = MagicMock()
    mock_openai.return_value = mock_client

    mock_choice = MagicMock()
    del mock_choice.message
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    mock_client.chat.completions.create.return_value = mock_response

    provider = OpenAIProvider()
    prompt = "Test prompt"

    with pytest.raises(AttributeError):
        provider.generate(prompt)


@patch("llm_eval_framework.providers.openai_provider.OpenAI")
def test_generate_with_openai_api_errors(mock_openai):
    # Tests that OpenAIProvider.generate raises exceptions as expected
    # when the OpenAI API client call raises various errors.
    
    mock_client = MagicMock()
    mock_openai.return_value = mock_client
    
    error_cases = [
        (ConnectionError("Network connection lost"), ConnectionError),
        (TimeoutError("API call timed out"), TimeoutError),
        (RuntimeError("Rate limit exceeded"), RuntimeError),
    ]

    provider = OpenAIProvider()
    prompt = "Test prompt for API error handling"

    for side_effect, expected_exception in error_cases:
        mock_client.chat.completions.create.side_effect = side_effect
        with pytest.raises(expected_exception) as exc_info:
            provider.generate(prompt)
        assert str(side_effect) in str(exc_info.value)


@patch("llm_eval_framework.providers.openai_provider.OpenAI")
def test_generate_error_propagation_and_failure_handling(mock_openai):
    # Regression test: ensures all exceptions from the OpenAI client propagate through generate()
    mock_client = MagicMock()
    mock_openai.return_value = mock_client

    provider = OpenAIProvider()
    prompt = "Test prompt for error propagation"

    # Define multiple exceptions to simulate
    exceptions_to_test = [
        ConnectionError("Simulated connection error"),
        TimeoutError("Simulated timeout error"),
        RuntimeError("Simulated runtime error"),
        ValueError("Simulated value error"),
        Exception("Simulated generic exception")
    ]

    for exc in exceptions_to_test:
        mock_client.chat.completions.create.side_effect = exc
        with pytest.raises(type(exc)) as ex_info:
            provider.generate(prompt)
        # Assert the exception string matches the simulated one
        assert str(exc) in str(ex_info.value)

    # Finally, clear side_effect after test to not affect other tests
    mock_client.chat.completions.create.side_effect = None
