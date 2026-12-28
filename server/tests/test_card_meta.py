"""Unit tests for card metadata utilities (Luhn checksum, formatting, issuer detection)."""

import unittest

from app.card_meta import detect_issuer, format_card_number, luhn_autocorrect, luhn_check


class CardMetaTestCase(unittest.TestCase):
    def test_luhn_valid_and_invalid(self) -> None:
        self.assertTrue(luhn_check("6222021001123456789"))
        self.assertTrue(luhn_check("4532 0151 1283 0366"))
        self.assertFalse(luhn_check("4532 0151 1283 0367"))
        self.assertFalse(luhn_check("12345"))

    def test_luhn_autocorrect_single_and_double_digit(self) -> None:
        # True valid Visa: 4532015112830366; simulate 1 wrong digit at index 13 ('8' instead of '3')
        truth = "4532015112830366"
        preds = []
        for idx, ch in enumerate(truth):
            if idx == 13:
                preds.append(
                    {
                        "digit": "8",
                        "confidence": 0.56,
                        "top3": [
                            {"digit": "8", "confidence": 0.56},
                            {"digit": "3", "confidence": 0.39},
                            {"digit": "5", "confidence": 0.05},
                        ],
                    }
                )
            else:
                preds.append(
                    {
                        "digit": ch,
                        "confidence": 0.98,
                        "top3": [
                            {"digit": ch, "confidence": 0.98},
                            {"digit": str((int(ch) + 1) % 10), "confidence": 0.015},
                            {"digit": str((int(ch) + 2) % 10), "confidence": 0.005},
                        ],
                    }
                )
        fixed, idxs, changed = luhn_autocorrect(preds)
        self.assertTrue(changed)
        self.assertEqual(fixed, truth)
        self.assertEqual(idxs, [13])

        # Already valid -> must remain untouched
        preds[13]["digit"] = "3"
        fixed2, idxs2, changed2 = luhn_autocorrect(preds)
        self.assertFalse(changed2)
        self.assertEqual(fixed2, truth)
        self.assertEqual(idxs2, [])

        # Simulate 2 uncertain wrong digits (index 10='3' instead of '8', index 13='8' instead of '3')
        preds[10] = {
            "digit": "3",
            "confidence": 0.52,
            "top3": [
                {"digit": "3", "confidence": 0.52},
                {"digit": "8", "confidence": 0.41},
                {"digit": "9", "confidence": 0.07},
            ],
        }
        preds[13] = {
            "digit": "8",
            "confidence": 0.55,
            "top3": [
                {"digit": "8", "confidence": 0.55},
                {"digit": "3", "confidence": 0.38},
                {"digit": "5", "confidence": 0.07},
            ],
        }
        fixed3, idxs3, changed3 = luhn_autocorrect(preds)
        self.assertTrue(changed3)
        self.assertEqual(fixed3, truth)
        self.assertEqual(idxs3, [10, 13])

        # High-confidence non-Luhn promotional/mockup card must NOT be corrupted
        mockup = "6217000090013600400"
        hi_preds = [
            {
                "digit": ch,
                "confidence": 0.92,
                "top3": [
                    {"digit": ch, "confidence": 0.92},
                    {"digit": str((int(ch) + 1) % 10), "confidence": 0.04},
                    {"digit": str((int(ch) + 2) % 10), "confidence": 0.02},
                ],
            }
            for ch in mockup
        ]
        fixed4, idxs4, changed4 = luhn_autocorrect(hi_preds)
        self.assertFalse(changed4)
        self.assertEqual(fixed4, mockup)
        self.assertEqual(idxs4, [])

    def test_issuer_detection(self) -> None:
        self.assertEqual(detect_issuer("6222021001123456789")["code"], "unionpay")
        self.assertEqual(detect_issuer("4532015112830366")["code"], "visa")
        self.assertEqual(detect_issuer("5412751234123456")["code"], "mastercard")
        self.assertEqual(detect_issuer("378282246310005")["code"], "amex")
        self.assertEqual(detect_issuer("3530111333300000")["code"], "jcb")

    def test_card_formatting(self) -> None:
        self.assertEqual(format_card_number("6222021001123456789"), "6222 0210 0112 3456 789")
        self.assertEqual(format_card_number("378282246310005"), "3782 822463 10005")


if __name__ == "__main__":
    unittest.main()
