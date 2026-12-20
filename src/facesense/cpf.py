"""Brazilian CPF helpers: normalization, check-digit validation and masking."""

from __future__ import annotations

import re


def normalize(cpf: str) -> str:
    return re.sub(r"\D", "", cpf or "")


def is_valid(cpf: str) -> bool:
    digits = normalize(cpf)
    if len(digits) != 11 or digits == digits[0] * 11:
        return False
    nums = [int(d) for d in digits]
    for size in (9, 10):
        total = sum(n * w for n, w in zip(nums[:size], range(size + 1, 1, -1)))
        check = (total * 10) % 11 % 10
        if check != nums[size]:
            return False
    return True


def format_cpf(cpf: str) -> str:
    d = normalize(cpf)
    return f"{d[:3]}.{d[3:6]}.{d[6:9]}-{d[9:]}" if len(d) == 11 else d


def mask(cpf: str | None) -> str | None:
    """`12345678909` -> `***.456.789-**`."""
    d = normalize(cpf or "")
    if len(d) != 11:
        return None
    return f"***.{d[3:6]}.{d[6:9]}-**"
