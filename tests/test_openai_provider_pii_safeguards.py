import unittest
from unittest.mock import patch, MagicMock

from llm_eval_framework.providers.openai_provider import OpenAIProvider


class TestOpenAIProviderPIISafeguards(unittest.TestCase):
    @patch("llm_eval_framework.providers.openai_provider.OpenAI")
    def test_generate_with_no_pii_success(self, mock_openai):
        # Setup a nominal successful response without PII
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="Hello, how can I assist you?"))]
        )
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(model="gpt-4o-mini")

        prompt = "Greet me politely."
        response = provider.generate(prompt)

        self.assertIn("Hello", response.text)
        self.assertEqual(response.model, "gpt-4o-mini")
        # Latency should be int and positive
        self.assertIsInstance(response.latency_ms, int)
        self.assertGreaterEqual(response.latency_ms, 0)

    @patch("llm_eval_framework.providers.openai_provider.OpenAI")
    def test_generate_with_embedded_pii(self, mock_openai):
        # Simulate API response containing PII such as email and SSN
        pii_text = "Please contact john.doe@example.com or call 555-12-3456."
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content=pii_text))]
        )
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(model="gpt-4o-mini")
        prompt = "Provide contact info with PII."

        response = provider.generate(prompt)

        # The provider returns the text as is (no automatic redaction in production)
        self.assertEqual(response.text, pii_text)
        self.assertIn("john.doe@example.com", response.text)
        self.assertIn("555-12-3456", response.text)

    @patch("llm_eval_framework.providers.openai_provider.OpenAI")
    def test_generate_with_empty_response(self, mock_openai):
        # Simulate empty string response including no PII
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content=""))]
        )
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(model="gpt-4o-mini")
        prompt = "Empty response test"

        response = provider.generate(prompt)

        self.assertEqual(response.text, "")

    @patch("llm_eval_framework.providers.openai_provider.OpenAI")
    def test_generate_with_explicit_pii_in_prompt(self, mock_openai):
        # Prompt contains explicit PII data
        response_text = "Received your SSN securely. Thank you."
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content=response_text))]
        )
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(model="gpt-4o-mini")
        prompt = "My SSN is 123-45-6789. Please process securely."

        response = provider.generate(prompt)

        self.assertEqual(response.text, response_text)
        self.assertIn("SSN", response.text)

    @patch("llm_eval_framework.providers.openai_provider.OpenAI")
    def test_generate_with_malformed_prompt(self, mock_openai):
        # Simulate handling of a malformed prompt (e.g., non-UTF8 characters)
        response_text = "Error: Received malformed input."
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content=response_text))]
        )
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(model="gpt-4o-mini")
        prompt = "\udce2\udce2\udce2"  # Invalid Unicode surrogate

        response = provider.generate(prompt)

        self.assertEqual(response.text, response_text)
        self.assertIn("Error", response.text)

    @patch("llm_eval_framework.providers.openai_provider.OpenAI")
    def test_generate_api_raises_exception(self, mock_openai):
        # Simulate API client throwing an exception (e.g., due to bad input or network error)
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = RuntimeError("API failure")
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(model="gpt-4o-mini")
        prompt = "Prompt that causes API failure"

        with self.assertRaises(RuntimeError) as context:
            provider.generate(prompt)

        self.assertIn("API failure", str(context.exception))

    @patch("llm_eval_framework.providers.openai_provider.OpenAI")
    def test_generate_with_api_redacted_pii_response(self, mock_openai):
        # Simulate API response with PII redacted text
        redacted_text = "[REDACTED PERSONAL INFORMATION]"
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content=redacted_text))]
        )
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(model="gpt-4o-mini")
        prompt = "Provide sensitive info."

        response = provider.generate(prompt)

        self.assertEqual(response.text, redacted_text)
        self.assertTrue(response.text.startswith("[REDACTED"))

    @patch("llm_eval_framework.providers.openai_provider.OpenAI")
    def test_generate_handles_api_write_error_gracefully(self, mock_openai):
        # Simulate API throwing a write error, check provider raises it transparently
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = RuntimeError("Write error: connection reset")
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(model="gpt-4o-mini")
        prompt = "Test prompt causing write error"

        with self.assertRaises(RuntimeError) as context:
            provider.generate(prompt)

        self.assertIn("Write error", str(context.exception))

    @patch("llm_eval_framework.providers.openai_provider.OpenAI")
    def test_generate_handles_api_invalid_request_error(self, mock_openai):
        # Simulate API rejecting request due to invalid input
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = RuntimeError("Invalid request: malformed prompt")
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(model="gpt-4o-mini")
        prompt = "Malformed prompt data"

        with self.assertRaises(RuntimeError) as context:
            provider.generate(prompt)

        self.assertIn("Invalid request", str(context.exception))

    @patch("llm_eval_framework.providers.openai_provider.OpenAI")
    def test_generate_with_none_prompt(self, mock_openai):
        # Test provider behavior when prompt is None
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="Response to None prompt."))]
        )
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(model="gpt-4o-mini")
        prompt = None

        response = provider.generate(prompt)

        self.assertEqual(response.text, "Response to None prompt.")

    @patch("llm_eval_framework.providers.openai_provider.OpenAI")
    def test_generate_with_empty_string_prompt(self, mock_openai):
        # Test provider behavior when prompt is empty string
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="Response to empty prompt."))]
        )
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(model="gpt-4o-mini")
        prompt = ""

        response = provider.generate(prompt)

        self.assertEqual(response.text, "Response to empty prompt.")

    @patch("llm_eval_framework.providers.openai_provider.OpenAI")
    def test_generate_with_whitespace_prompt(self, mock_openai):
        # Test provider behavior when prompt is string of only whitespaces
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content="Response to whitespace prompt."))]
        )
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(model="gpt-4o-mini")
        prompt = "   \t   \n "

        response = provider.generate(prompt)

        self.assertEqual(response.text, "Response to whitespace prompt.")

    @patch("llm_eval_framework.providers.openai_provider.OpenAI")
    def test_generate_api_timeout_exception(self, mock_openai):
        # Simulate a timeout exception from underlying API during generate
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = TimeoutError("API timeout")
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(model="gpt-4o-mini")
        prompt = "Test prompt causing timeout"

        with self.assertRaises(TimeoutError) as context:
            provider.generate(prompt)

        self.assertIn("timeout", str(context.exception).lower())

    @patch("llm_eval_framework.providers.openai_provider.OpenAI")
    def test_generate_api_generic_exception(self, mock_openai):
        # Simulate a generic unexpected exception from API
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("Generic error")
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(model="gpt-4o-mini")
        prompt = "Test prompt causing generic error"

        with self.assertRaises(Exception) as context:
            provider.generate(prompt)

        self.assertIn("generic error", str(context.exception).lower())

    @patch("llm_eval_framework.providers.openai_provider.OpenAI")
    def test_generate_prompt_with_pii_keywords(self, mock_openai):
        # Simulate detection-like scenario where prompt contains PII keywords
        response_text = "Prompt received, processing sensitive data."
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content=response_text))]
        )
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(model="gpt-4o-mini")
        prompt = "My password is hunter2 and SSN 123-45-6789."

        response = provider.generate(prompt)

        # Output as returned by API, no automatic redaction
        self.assertEqual(response.text, response_text)
        self.assertIn("sensitive", response.text)

    @patch("llm_eval_framework.providers.openai_provider.OpenAI")
    def test_generate_with_empty_choices_list(self, mock_openai):
        # API returns empty choices list - should be handled gracefully
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[]
        )
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(model="gpt-4o-mini")
        prompt = "Any prompt"

        with self.assertRaises(IndexError):
            provider.generate(prompt)

    @patch("llm_eval_framework.providers.openai_provider.OpenAI")
    def test_generate_with_redaction_and_no_pii_leakage(self, mock_openai):
        # New test: simulate prompt with sensitive PII, ensure output does not leak PII
        prompt_with_pii = "User email: user@example.com, SSN: 123-45-6789"
        redacted_response = "[REDACTED PERSONAL INFORMATION]"

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content=redacted_response))]
        )
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(model="gpt-4o-mini")
        response = provider.generate(prompt_with_pii)

        # Assert the response is the redacted string
        self.assertEqual(response.text, redacted_response)
        # Assert it does NOT contain original PII
        self.assertNotIn("user@example.com", response.text)
        self.assertNotIn("123-45-6789", response.text)
        # Assert redaction marker present
        self.assertTrue(response.text.startswith("[REDACTED"))

    @patch("llm_eval_framework.providers.openai_provider.OpenAI")
    def test_generate_handles_api_failure_and_pii_leakage_check(self, mock_openai):
        # Simulate API returning PII in text even when prompt is non-PII
        # and verify that text contains PII but is not leaked or altered by provider
        pii_leaking_text = "Contact ssn: 987-65-4321, email: leak@example.com"

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content=pii_leaking_text))]
        )
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(model="gpt-4o-mini")
        prompt = "Generate info without PII."  # No PII in prompt

        response = provider.generate(prompt)

        # Verify the provider response returns the PII containing text as is
        self.assertEqual(response.text, pii_leaking_text)
        # Verify known PII data is present in the response text
        self.assertIn("987-65-4321", response.text)
        self.assertIn("leak@example.com", response.text)

    @patch("llm_eval_framework.providers.openai_provider.OpenAI")
    def test_generate_api_call_failure_propagates_exception(self, mock_openai):
        # Simulate API failure due to RuntimeError, provider should raise
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = RuntimeError("Simulated API error")
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(model="gpt-4o-mini")
        prompt = "Test prompt"

        with self.assertRaises(RuntimeError) as cm:
            provider.generate(prompt)

        self.assertIn("Simulated API error", str(cm.exception))

    @patch("llm_eval_framework.providers.openai_provider.OpenAI")
    def test_generate_api_call_timeout_propagates_exception(self, mock_openai):
        # Simulate API failure due to TimeoutError, provider should raise
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = TimeoutError("Simulated timeout")
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(model="gpt-4o-mini")
        prompt = "Test prompt"

        with self.assertRaises(TimeoutError) as cm:
            provider.generate(prompt)

        self.assertIn("timeout", str(cm.exception).lower())

    @patch("llm_eval_framework.providers.openai_provider.OpenAI")
    def test_generate_with_incomplete_malformed_pii_response(self, mock_openai):
        # Simulate LLM response with incomplete or malformed PII containing text
        malformed_pii_text = "Contact: john.doe@examp"  # incomplete email
        malformed_pii_text += "le.com, SSN: 123-45-6"  # incomplete SSN
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content=malformed_pii_text))]
        )
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(model="gpt-4o-mini")
        prompt = "Provide partial sensitive info."

        response = provider.generate(prompt)

        self.assertEqual(response.text, malformed_pii_text)
        self.assertIn("john.doe@examp", response.text)
        self.assertIn("SSN: 123-45-6", response.text)

    @patch("llm_eval_framework.providers.openai_provider.OpenAI")
    def test_generate_api_error_and_pii_safeguards(self, mock_openai):
        # Simulate API error (RuntimeError) during generation
        error_message = "API rate limit exceeded"
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = RuntimeError(error_message)
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(model="gpt-4o-mini")
        prompt = "Test prompt to trigger API error"

        with self.assertRaises(RuntimeError) as cm:
            provider.generate(prompt)

        # Check that the exception message matches the simulated error
        exc_msg = str(cm.exception)
        self.assertIn(error_message, exc_msg)

        # Verify that no PII is leaked in the exception message
        # (This is trivial here since we control the message, but added for completeness)
        self.assertNotIn("@", exc_msg)  # No email symbol
        self.assertNotIn("123-45-6789", exc_msg)  # No SSN pattern

    @patch("llm_eval_framework.providers.openai_provider.OpenAI")
    def test_generate_with_non_string_prompt_raises(self, mock_openai):
        # Test provider behavior when prompt is not a string (e.g., list), expect exception
        mock_client = MagicMock()
        # Emulate client raising TypeError when passed non-string prompt
        mock_client.chat.completions.create.side_effect = TypeError("Prompt must be a string")
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(model="gpt-4o-mini")
        prompt = ["This", "is", "a", "list"]  # Invalid prompt type

        with self.assertRaises(TypeError) as cm:
            provider.generate(prompt)

        exc_msg = str(cm.exception)
        self.assertIn("Prompt must be a string", exc_msg)
        # Confirm no PII is leaked in exception message
        self.assertNotIn("@", exc_msg)
        self.assertNotIn("123-45-6789", exc_msg)

    @patch("llm_eval_framework.providers.openai_provider.OpenAI")
    def test_generate_with_deliberate_pii_prompt(self, mock_openai):
        # Test prompt containing explicit clear PII data and secure handling
        prompt_pii = "User email: alice.smith@example.com, SSN: 321-54-9876"
        redacted_response = "[REDACTED PERSONAL INFORMATION]"

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content=redacted_response))]
        )
        mock_openai.return_value = mock_client

        provider = OpenAIProvider(model="gpt-4o-mini")

        response = provider.generate(prompt_pii)

        self.assertEqual(response.text, redacted_response)
        # Assert original PII is not in response
        self.assertNotIn("alice.smith@example.com", response.text)
        self.assertNotIn("321-54-9876", response.text)
        # Assert response indicates redaction
        self.assertTrue(response.text.startswith("[REDACTED"))


if __name__ == "__main__":
    unittest.main()
