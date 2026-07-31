"""
GroqLLM — concrete BaseLLM implementation using the Groq API.

Uses the official `groq` Python SDK. Retries on transient failures
(rate limits, timeouts, connection errors) with exponential backoff:
1s, 2s, 4s, then raises GroqLLMError so the caller can handle it
as a single, predictable failure mode.

API key is read from settings.groq_api_key (existing config field) —
not from a raw os.environ lookup, to stay consistent with the rest
of the codebase's settings pattern.
"""

from __future__ import annotations
import time

from groq import Groq, GroqError

from backend.core.config import settings
from backend.core.logging import logger
from backend.llm.base import BaseLLM

MAX_RETRIES = 3
BACKOFF_BASE_SECONDS = 1.0  # 1s, 2s, 4s


class GroqLLMError(RuntimeError):
    """Raised when Groq API calls fail after exhausting all retries."""
    pass


class GroqLLM(BaseLLM):
    """Groq-backed implementation of BaseLLM using llama-3.1-70b-versatile."""

    def __init__(self) -> None:
        if not settings.groq_api_key:
            logger.warning(
                "GROQ_API_KEY is empty in settings — Groq calls will fail. "
                "Set groq_api_key in your .env file."
            )
        self._client = Groq(api_key=settings.groq_api_key)
        self._model = settings.llm_model_name
        logger.info(f"GroqLLM initialised with model: {self._model}")

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """
        Call Groq's chat completion endpoint with retry on transient failure.

        temperature/max_tokens default to the live settings.LLM_TEMPERATURE /
        settings.LLM_MAX_TOKENS when not passed explicitly, rather than a
        hardcoded literal. This used to default max_tokens to 1024 here,
        which silently overrode settings.LLM_MAX_TOKENS (2048) for any
        caller that didn't pass max_tokens explicitly — truncating long
        answers well below the configured limit.

        Raises:
            GroqLLMError: if all retries are exhausted.
        """
        if temperature is None:
            temperature = settings.LLM_TEMPERATURE
        if max_tokens is None:
            max_tokens = settings.LLM_MAX_TOKENS

        last_error: Exception | None = None

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                choice = response.choices[0]
                text = choice.message.content

                logger.info(
                    f"Groq response — finish_reason={choice.finish_reason!r}, "
                    f"completion_tokens={response.usage.completion_tokens}, "
                    f"prompt_tokens={response.usage.prompt_tokens}, "
                    f"max_tokens_requested={max_tokens}, "
                    f"answer_char_len={len(text) if text else 0}"
                )
                if choice.finish_reason == "length":
                    logger.warning(
                        f"Groq response was TRUNCATED — hit max_tokens={max_tokens} "
                        f"before the model finished generating. Raise "
                        f"settings.LLM_MAX_TOKENS if this recurs."
                    )
                logger.debug(f"Groq call succeeded on attempt {attempt}")
                return text

            except GroqError as e:
                last_error = e
                logger.warning(
                    f"Groq API error on attempt {attempt}/{MAX_RETRIES}: {e}"
                )
            except Exception as e:
                # Network errors, timeouts, etc. — also retryable
                last_error = e
                logger.warning(
                    f"Unexpected error calling Groq on attempt {attempt}/{MAX_RETRIES}: {e}"
                )

            if attempt < MAX_RETRIES:
                backoff = BACKOFF_BASE_SECONDS * (2 ** (attempt - 1))
                logger.info(f"Retrying Groq call in {backoff:.0f}s...")
                time.sleep(backoff)

        logger.error(f"Groq call failed after {MAX_RETRIES} attempts: {last_error}")
        raise GroqLLMError(f"Groq API call failed after {MAX_RETRIES} retries") from last_error
