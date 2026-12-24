"""Unit tests for card metadata utilities (Luhn checksum, formatting, issuer detection)."""

import unittest

from app.card_meta import detect_issuer, format_card_number, luhn_check


class CardMetaTestCase(unittest.TestCase):
    def test_luhn_valid_and_invalid(self) -> None:
        self.assertTrue(luhn_check("6222021001123456789"))
        self.assertTrue(luhn_check("4532 0151 1283 0366"))
        self.assertFalse(luhn_check("4532 0151 1283 0367"))
        self.assertFalse(luhn_check("12345"))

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
