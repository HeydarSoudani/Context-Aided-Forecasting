"""The generators, and how a hosted-API call reaches its provider.

``api``             ``APIGenerator``: hosted APIs (OpenRouter, Anthropic, OpenAI, ...)
``vllm``            ``VLLMGenerator``: a self-hosted vLLM server
``routing``         a model name -> the LiteLLM config / client that serves it
``litellm_client``  ``LiteLLMClient``: the transport (retries, sync over async)

Nothing is imported here: the API side needs ``litellm``, the vLLM side only ``openai``, and a run
loads the one it uses (``generator.factory.create_generator``).
"""
