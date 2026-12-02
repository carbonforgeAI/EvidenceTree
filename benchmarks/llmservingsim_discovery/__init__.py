"""LLMServingSim intervention-response discovery campaign for EvidenceTree.

The public campaign objects are imported lazily. This keeps the infrastructure
bootstrap modules genuinely standard-library-only before the pinned Mila agent
runtime has been built, while preserving the package's existing public API.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORT_MODULES = {
    "FrozenProposal": "carbonforge_minilab_host.servingsim.schema",
    "MechanismClass": "carbonforge_minilab_host.servingsim.schema",
    "ResponsePrediction": "carbonforge_minilab_host.servingsim.schema",
}

__all__ = list(_EXPORT_MODULES)


def __getattr__(name: str) -> Any:
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(name)
    module = importlib.import_module(module_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted((*globals(), *__all__))
