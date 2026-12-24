"""Bank card number utilities: Luhn checksum, formatting, and issuer (BIN) detection."""

from __future__ import annotations

import re


def clean_digits(raw: str) -> str:
    return re.sub(r"\D+", "", raw or "")


def luhn_check(card_number: str) -> bool:
    """Validate card number using the Luhn mod-10 algorithm."""
    digits = clean_digits(card_number)
    if len(digits) < 12 or len(digits) > 19:
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        n = ord(ch) - 48
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def format_card_number(card_number: str) -> str:
    digits = clean_digits(card_number)
    if len(digits) == 15 and digits.startswith(("34", "37")):
        return f"{digits[:4]} {digits[4:10]} {digits[10:]}"
    return " ".join(digits[i : i + 4] for i in range(0, len(digits), 4))


def detect_issuer(card_number: str) -> dict[str, str]:
    digits = clean_digits(card_number)
    if not digits:
        return {"code": "unknown", "name": "未识别发卡组织", "en": "Unknown"}

    if digits.startswith(("62", "81")):
        return {"code": "unionpay", "name": "中国银联", "en": "UnionPay"}
    if digits.startswith("4"):
        return {"code": "visa", "name": "Visa", "en": "Visa"}
    if len(digits) >= 2 and 51 <= int(digits[:2]) <= 55:
        return {"code": "mastercard", "name": "万事达卡", "en": "Mastercard"}
    if len(digits) >= 4 and 2221 <= int(digits[:4]) <= 2720:
        return {"code": "mastercard", "name": "万事达卡", "en": "Mastercard"}
    if digits.startswith(("34", "37")):
        return {"code": "amex", "name": "美国运通", "en": "American Express"}
    if len(digits) >= 4 and 3528 <= int(digits[:4]) <= 3589:
        return {"code": "jcb", "name": "JCB", "en": "JCB"}
    if digits.startswith(("6011", "65")) or (len(digits) >= 3 and 644 <= int(digits[:3]) <= 649):
        return {"code": "discover", "name": "Discover", "en": "Discover"}

    return {"code": "other", "name": "其他银行卡", "en": "Bank Card"}
