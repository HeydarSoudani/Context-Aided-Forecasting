"""Self-hosted vLLM servers: which models we serve and how, and running them.

``registry``  ``ServerSpec`` and ``SERVERS``: every model's server settings; ``spec_for``
``process``   ``VLLMServer``, ``plan``, ``serve``: start / stop / GPUs
``__main__``  ``python -m generator.vllm_server serve <model>`` (``list``)

The client that talks to a running server is ``generator.providers.vllm.VLLMGenerator``.
Importing this package starts nothing and imports neither ``vllm`` nor ``torch``.
"""

from .process import VLLMServer, plan, serve
from .registry import SERVERS, ServerSpec, VLLMServerError, require_spec, server_spec, spec_for

__all__ = ["SERVERS", "ServerSpec", "VLLMServerError", "server_spec", "require_spec", "spec_for",
           "VLLMServer", "plan", "serve"]
