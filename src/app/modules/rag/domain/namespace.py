"""Namespaces isolate knowledge bases (per project, tenant, product…).

Every read and write is scoped to exactly one namespace; there is no
cross-namespace search. The caller decides what a namespace means.
"""

import re

from app.shared.domain.errors import ValidationError

PATTERN = r"^[a-z0-9][a-z0-9_.:-]{0,63}$"
_NAMESPACE = re.compile(PATTERN)


def ensure_namespace(value: str) -> str:
    if not _NAMESPACE.fullmatch(value):
        raise ValidationError(
            "Invalid namespace.",
            [{"path": "namespace", "message": f"must match {PATTERN}"}],
        )
    return value
