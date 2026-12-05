
import os

import time
import warnings

import requests

#=======================================
#A reliable client for the chat API 
#=======================================

MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05
MAX_RETRIES = 3

URL = "https://openrouter.ai/api/v1/chat/completions"


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Send chat messages to the LLM and return the assistant's text.

    Default mode uses mock_llm.
    Set LLM_MODE=live to use the real API.

    Retries only HTTP 429 responses, with a maximum of
    three retries using exponential backoff.

    Args:
        messages: List of conversation messages.
        temperature: Model sampling temperature.
        max_tokens: Maximum completion tokens.

    Returns:
        Assistant response as a string.

    Raises:
        RuntimeError: For unsuccessful HTTP responses or invalid response formats.
        ValueError: For an unsupported LLM_MODE.
        EnvironmentError: If the live API key is missing.
    """
    mode = os.getenv("LLM_MODE", "mock").strip().lower()

    # Configure mock or live mode
    if mode == "live":

        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise EnvironmentError(
                "LLM_MODE is live, but OPENROUTER_API_KEY is not set."
            )

        live_url = os.getenv("LLM_URL") or URL
        mock_llm = None

    elif mode == "mock":

        api_key = os.getenv("MOCK_LLM_API_KEY", "mock-key")
        live_url = None

        import mock_llm

    else:
        raise ValueError(
            f"Unsupported LLM_MODE: {mode}. Use mock or live."
        )

    # Build headers
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    # Build request payload
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    retries = 0

    while True:

        # Send request
        if mode == "live":

            response = requests.post(live_url, headers=headers, json=payload, timeout=30)

        else:

            response = mock_llm.post(mock_llm.URL, headers=headers, json=payload)

        status = response.status_code

        # Handle successful response
        if status == 200:

            try:
                data = response.json()

                choice = data["choices"][0]

                response = choice["message"]["content"]

                finish_reason = choice.get("finish_reason")

            except (KeyError, IndexError, TypeError, ValueError) as exc:

                raise RuntimeError(
                    "The LLM returned HTTP 200, but the response "
                    "did not have the expected format."
                ) from exc

            if not isinstance(response, str):

                raise RuntimeError(
                    "The assistant response was not a text string."
                )

            # Check whether response was truncated
            if finish_reason == "length":

                warnings.warn(
                    "The response ended because max_tokens was reached. "
                    "The returned text may be incomplete.",
                    RuntimeWarning,
                    stacklevel=2
                )

            return response

        # Handle rate limiting
        response_detail = getattr(response, "text", "")

        if status == 429:

            if retries >= MAX_RETRIES:

                raise RuntimeError(
                    f"HTTP 429 continued after {MAX_RETRIES} retries. "
                    f"Response: {response_detail}"
                )

            delay = BASE_DELAY * (2 ** retries)

            time.sleep(delay)

            retries += 1

            continue

        # Handle client errors without retrying
        if status in (400, 401, 404):

            explanations = {
                400: "Bad request. Check the request payload.",
                401: "Unauthorized. Check the API key.",
                404: "Endpoint or model not found."
            }

            raise RuntimeError(
                f"{explanations[status]} "
                f"HTTP {status}. Response: {response_detail}"
            )

        # Handle other unsuccessful responses
        raise RuntimeError(
            f"Unexpected HTTP status {status}. "
            f"Response: {response_detail}"
        )


