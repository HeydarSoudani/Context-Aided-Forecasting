"""One LLM call, through litellm (OpenRouter by default: ``OPENROUTER_API_KEY``).

Every LLM step of the pipeline goes through ``complete`` so the model, the
retries and the logging live in one place. The model is set in
``experiments/configs/build_dataset.yaml`` (``llm.model``), never in code.
"""

import time


def complete(messages: list[dict], *, model: str, temperature: float = 0.0,
             max_tokens: int | None = None, max_retries: int = 3, **kwargs) -> str:
    if not model:
        raise ValueError("llm.model is not set: set it in experiments/configs/build_dataset.yaml")
    import litellm  # imported here: the LLM-free stages do not need it

    for attempt in range(max_retries + 1):
        try:
            resp = litellm.completion(model=model, messages=messages, temperature=temperature,
                                      max_tokens=max_tokens, **kwargs)
            return resp.choices[0].message.content or ""
        except Exception:
            if attempt == max_retries:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")
