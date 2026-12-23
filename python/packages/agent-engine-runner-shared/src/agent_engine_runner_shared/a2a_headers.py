"""Platform-internal A2A header handling.

Kept out of the documented modules in ``pydoc-markdown.yml`` so the helper is
not part of the public API reference.
"""

from typing import Dict, Optional


def without_a2a_headers(headers: Optional[Dict[str, str]]) -> Optional[Dict[str, str]]:
    """Return ``headers`` without the platform-internal ``a2a-`` entries.

    The prefix is matched case-insensitively, as the Orchestration Engine
    matches it. ``None`` is returned unchanged, so a request
    that carried no custom headers still sends ``null`` rather than ``{}``.
    """
    if headers is None:
        return None
    return {k: v for k, v in headers.items() if not k.lower().startswith("a2a-")}
