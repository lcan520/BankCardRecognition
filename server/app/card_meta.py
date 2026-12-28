"""Bank card number utilities: Luhn checksum, formatting, and issuer (BIN) detection."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Tuple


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


def luhn_autocorrect(
    preds: List[Dict[str, Any]],
    max_edits: int = 2,
    min_alt_prob: float = 0.15,
    max_top1_conf_to_edit: float = 0.72,
    min_alt_ratio: float = 0.30,
) -> Tuple[str, List[int], bool]:
    """
    Use Luhn mod-10 + Top-3 joint log-probability decoding to auto-correct 1-2 genuinely uncertain digits.

    Safety guard: never overwrites a high-confidence digit (>= max_top1_conf_to_edit) or substitutes a
    tiny residual candidate (< min_alt_prob or < min_alt_ratio * top1_conf), preventing corruption of
    non-Luhn promotional/demo card numbers.

    Returns:
        (final_card_number, corrected_indices, was_corrected)
    """
    raw = "".join(str(p.get("digit", "")) for p in preds)
    n = len(preds)
    if n < 12 or n > 19 or luhn_check(raw):
        return raw, [], False

    base_digits = [str(p["digit"]) for p in preds]
    base_probs = [max(float(p.get("confidence", 0.01)), 1e-6) for p in preds]
    base_logp = sum(math.log(p) for p in base_probs)

    # Only allow edits at genuinely uncertain positions with a credible runner-up
    alts: List[List[Tuple[str, float]]] = []
    for i, p in enumerate(preds):
        top1_d = base_digits[i]
        top1_c = base_probs[i]
        pos_alts: List[Tuple[str, float]] = []
        if top1_c < max_top1_conf_to_edit:
            for cand in p.get("top3", []):
                cd = str(cand.get("digit", ""))
                cc = float(cand.get("confidence", 0.0))
                if cd and cd != top1_d and cc >= min_alt_prob and (cc / top1_c) >= min_alt_ratio:
                    pos_alts.append((cd, cc))
        alts.append(pos_alts)

    # 1) Try 1-digit Luhn-valid substitutions across uncertain positions
    best_1: Tuple[float, str, List[int]] | None = None
    for i in range(n):
        for cd, cc in alts[i]:
            cand_digits = base_digits.copy()
            cand_digits[i] = cd
            cand_num = "".join(cand_digits)
            if not luhn_check(cand_num):
                continue
            issuer_bonus = 0.35 if detect_issuer(cand_num)["code"] not in {"unknown", "other"} else 0.0
            score = base_logp - math.log(base_probs[i]) + math.log(max(cc, 1e-6)) + issuer_bonus
            if best_1 is None or score > best_1[0]:
                best_1 = (score, cand_num, [i])

    if best_1 is not None:
        return best_1[1], best_1[2], True

    # 2) Try 2-digit substitutions strictly among the 5 most uncertain positions
    if max_edits >= 2:
        uncertain = sorted(
            [i for i in range(n) if base_probs[i] < max_top1_conf_to_edit and alts[i]],
            key=lambda i: base_probs[i],
        )[:5]
        best_2: Tuple[float, str, List[int]] | None = None
        for a_idx in range(len(uncertain)):
            i = uncertain[a_idx]
            for b_idx in range(a_idx + 1, len(uncertain)):
                j = uncertain[b_idx]
                for d1, c1 in alts[i]:
                    for d2, c2 in alts[j]:
                        cand_digits = base_digits.copy()
                        cand_digits[i] = d1
                        cand_digits[j] = d2
                        cand_num = "".join(cand_digits)
                        if not luhn_check(cand_num):
                            continue
                        issuer_bonus = 0.35 if detect_issuer(cand_num)["code"] not in {"unknown", "other"} else 0.0
                        score = (
                            base_logp
                            - math.log(base_probs[i])
                            - math.log(base_probs[j])
                            + math.log(max(c1, 1e-6))
                            + math.log(max(c2, 1e-6))
                            + issuer_bonus
                        )
                        if best_2 is None or score > best_2[0]:
                            best_2 = (score, cand_num, [i, j])
        if best_2 is not None:
            return best_2[1], best_2[2], True

    return raw, [], False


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
