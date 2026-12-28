"""End-to-end tests for BankCardRecognition FastAPI backend, OpenCV segmenter, and TF 2.x model."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

SERVER_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SERVER_DIR.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from app.card_segmenter import segment_bank_card  # noqa: E402
from app.main import app, card_detector, predictor  # noqa: E402


def _load_mono_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\consolab.ttf",
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\courbd.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def render_test_card_png(
    formatted_number: str,
    color_a: tuple[int, int, int] = (29, 78, 216),
    color_b: tuple[int, int, int] = (15, 118, 110),
    text_color: tuple[int, int, int] = (248, 250, 252),
    shadow_color: tuple[int, int, int] = (0, 0, 0),
    shadow_alpha: float = 0.42,
) -> bytes:
    """Render a realistic 640x404 card image matching the frontend sample presets."""
    w, h = 640, 404
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = np.clip((xx / w + yy / h) * 0.5, 0.0, 1.0)[..., None]
    bg = np.array(color_a, dtype=np.float32) * (1 - t) + np.array(color_b, dtype=np.float32) * t
    img = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.ellipse((340, -110, 700, 250), fill=(255, 255, 255, 20))
    od.ellipse((-40, 230, 260, 530), fill=(255, 255, 255, 20))
    od.rounded_rectangle((54, 118, 128, 172), radius=10, fill=(245, 198, 72, 255), outline=(120, 53, 15, 100), width=2)
    od.rectangle((72, 118, 110, 172), outline=(120, 53, 15, 90), width=2)
    od.line((54, 145, 128, 145), fill=(120, 53, 15, 90), width=2)

    title_font = _load_mono_font(22)
    num_font = _load_mono_font(34)
    small_font = _load_mono_font(15)
    od.text((54, 52), "DEMO BANK · SAMPLE", fill=(255, 255, 255, 224), font=title_font)
    od.text((56, 224), formatted_number, fill=(*shadow_color, int(255 * shadow_alpha)), font=num_font)
    od.text((54, 222), formatted_number, fill=(*text_color, 255), font=num_font)
    od.text((54, 326), "VALID THRU 12/29", fill=(255, 255, 255, 185), font=small_font)
    od.text((470, 326), "UNIONPAY", fill=(255, 255, 255, 185), font=small_font)

    composited = Image.alpha_composite(img, overlay).convert("RGB")
    bgr = cv2.cvtColor(np.array(composited), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    return buf.tobytes()


class BackendE2ETestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_01_health_endpoint(self) -> None:
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["version"], "2.2.0")
        self.assertIn("modelLoaded", body)
        self.assertIn("modelRuntime", body)
        self.assertIn("ttaEnabled", body)
        self.assertIn("luhnAutocorrectEnabled", body)
        self.assertIn("detectorLoaded", body)
        self.assertIn("detectorBackend", body)
        self.assertIn("detectorRuntime", body)
        self.assertIn("stripDetectorLoaded", body)

    def test_02_segmenter_bank_card_variants(self) -> None:
        cases = [
            ("UnionPay 19-digit blue", "6222 0210 0112 3456 789", 19, (29, 78, 216), (15, 118, 110), (248, 250, 252)),
            ("Visa 16-digit gold", "4532 0151 1283 0366", 16, (180, 83, 9), (217, 119, 6), (255, 251, 235)),
            ("Mastercard 16-digit slate", "5412 7512 3412 3456", 16, (30, 41, 59), (51, 65, 85), (241, 245, 249)),
            ("Silver light card dark text", "6225 8801 2345 6789", 16, (218, 224, 232), (240, 244, 248), (30, 41, 59)),
            ("Amex 15-digit teal", "3782 822463 10005", 15, (15, 118, 110), (14, 165, 233), (248, 250, 252)),
        ]
        for label, formatted, expected_len, ca, cb, tc in cases:
            with self.subTest(case=label):
                png_bytes = render_test_card_png(formatted, ca, cb, tc)
                arr = np.frombuffer(png_bytes, dtype=np.uint8)
                img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                seg = segment_bank_card(img_bgr, input_size=24)
                self.assertEqual(
                    len(seg.digits),
                    expected_len,
                    f"{label}: expected {expected_len} digits, got {len(seg.digits)}",
                )
                self.assertTrue(seg.strip_base64.startswith("data:image/png;base64,"))
                self.assertTrue(seg.annotated_card_base64.startswith("data:image/png;base64,"))
                for d in seg.digits:
                    self.assertEqual(d.crop_rgb_24.shape, (24, 24, 3))
                    self.assertEqual(d.crop_rgb_24.dtype, np.uint8)
                    self.assertTrue(d.crop_base64.startswith("data:image/png;base64,"))

    def test_02b_segmenter_challenging_real_world_conditions(self) -> None:
        # 1) Tilted handheld card (+5 deg)
        base_png = render_test_card_png("4532 0151 1283 0366", (29, 78, 216), (15, 118, 110), (248, 250, 252))
        base_bgr = cv2.imdecode(np.frombuffer(base_png, np.uint8), cv2.IMREAD_COLOR)
        h, w = base_bgr.shape[:2]
        M_rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 5.0, 1.0)
        tilted = cv2.warpAffine(base_bgr, M_rot, (w, h), borderMode=cv2.BORDER_REPLICATE)
        seg_tilted = segment_bank_card(tilted, input_size=24)
        self.assertEqual(len(seg_tilted.digits), 16, f"Tilted +5 deg: got {len(seg_tilted.digits)}")

        # 2) Card placed on a dark desk background (tests perspective quad rectification)
        desk = np.full((620, 920, 3), 38, dtype=np.uint8)
        desk[108 : 108 + h, 140 : 140 + w] = base_bgr
        seg_desk = segment_bank_card(desk, input_size=24)
        self.assertEqual(len(seg_desk.digits), 16, f"Card on desk: got {len(seg_desk.digits)}")

        # 3) Glare spotlight + mild camera blur + noise
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        glare = np.exp(-((xx - 480) ** 2 + (yy - 230) ** 2) / (2 * 140**2))[..., None] * 70.0
        rng = np.random.default_rng(42)
        noisy = np.clip(base_bgr.astype(np.float32) + glare + rng.normal(0, 4.0, base_bgr.shape), 0, 255).astype(np.uint8)
        noisy = cv2.GaussianBlur(noisy, (3, 3), 0.7)
        seg_noisy = segment_bank_card(noisy, input_size=24)
        self.assertEqual(len(seg_noisy.digits), 16, f"Glare+blur+noise: got {len(seg_noisy.digits)}")

        # 4) Pure 3D embossed same-color plastic relief (bright top-left rim + dark bottom-right rim)
        bg = np.full((h, w, 3), (175, 205, 160), dtype=np.uint8)  # BGR mint green like real sample cards
        mask_pil = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask_pil).text((54, 222), "6222 0210 0112 3456", fill=255, font=_load_mono_font(34))
        alpha = np.array(mask_pil, dtype=np.float32) / 255.0
        hi = np.clip(alpha - cv2.warpAffine(alpha, np.float32([[1, 0, 2], [0, 1, 2]]), (w, h)), 0, 1)
        sh = np.clip(cv2.warpAffine(alpha, np.float32([[1, 0, -2], [0, 1, -2]]), (w, h)) - alpha, 0, 1)
        embossed = np.clip(bg.astype(np.float32) + hi[..., None] * 75.0 - sh[..., None] * 75.0, 0, 255).astype(np.uint8)
        seg_emb = segment_bank_card(embossed, input_size=24)
        self.assertEqual(len(seg_emb.digits), 16, f"Same-color 3D embossed: got {len(seg_emb.digits)}")

        # 5) Perspective-skewed trapezoid card lying on a noisy gray desk
        desk2 = np.full((660, 960, 3), 55, dtype=np.uint8)
        desk2 = np.clip(desk2.astype(np.int32) + rng.integers(-6, 7, desk2.shape), 0, 255).astype(np.uint8)
        src_pts = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        dst_pts = np.array([[155, 118], [790, 96], [820, 520], [130, 535]], dtype=np.float32)
        M_persp = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped_card = cv2.warpPerspective(base_bgr, M_persp, (960, 660))
        mask_quad = np.zeros((660, 960), dtype=np.uint8)
        cv2.fillConvexPoly(mask_quad, dst_pts.astype(np.int32), 255)
        desk2[mask_quad > 0] = warped_card[mask_quad > 0]
        seg_persp = segment_bank_card(desk2, input_size=24)
        self.assertEqual(len(seg_persp.digits), 16, f"Perspective-skewed card on desk: got {len(seg_persp.digits)}")

    def test_03_api_error_handling(self) -> None:
        r_empty = self.client.post("/api/recognize/card", files={"file": ("empty.png", b"", "image/png")})
        self.assertEqual(r_empty.status_code, 400)

        r_txt = self.client.post("/api/recognize/card", files={"file": ("note.txt", b"hello", "text/plain")})
        self.assertEqual(r_txt.status_code, 400)

        r_corrupt = self.client.post("/api/recognize/card", files={"file": ("bad.jpg", b"not-a-jpeg", "image/jpeg")})
        self.assertEqual(r_corrupt.status_code, 400)

        r_big = self.client.post(
            "/api/recognize/digit",
            files={"file": ("big.png", b"\x89PNG" + b"\x00" * (10 * 1024 * 1024 + 10), "image/png")},
        )
        self.assertEqual(r_big.status_code, 413)

        blank = np.full((300, 480, 3), 245, dtype=np.uint8)
        ok, buf = cv2.imencode(".png", blank)
        self.assertTrue(ok)
        r_blank = self.client.post("/api/recognize/card", files={"file": ("blank.png", buf.tobytes(), "image/png")})
        self.assertEqual(r_blank.status_code, 200)
        self.assertFalse(r_blank.json()["success"])
        self.assertTrue(r_blank.json()["annotatedCardImage"].startswith("data:image/png;base64,"))

    def test_04_model_single_digits_e2e(self) -> None:
        if not predictor.is_loaded:
            self.skipTest("No model weights loaded in server/models/")
        img_dir = REPO_ROOT / "ml" / "test_images"
        labeled = [
            ("1_1.bmp", "1"),
            ("2_1.bmp", "2"),
            ("3_1.bmp", "3"),
            ("3_2.bmp", "3"),
            ("5_1.bmp", "5"),
            ("8_1.bmp", "8"),
            ("8_2.bmp", "8"),
            ("9_1.bmp", "9"),
        ]
        hits = 0
        details = []
        for fname, truth in labeled:
            data = (img_dir / fname).read_bytes()
            resp = self.client.post("/api/recognize/digit", files={"file": (fname, data, "image/bmp")})
            self.assertEqual(resp.status_code, 200, f"{fname}: {resp.text}")
            body = resp.json()
            self.assertTrue(body["success"])
            self.assertEqual(body["digitCount"], 1)
            pred = body["digits"][0]["digit"]
            conf = body["digits"][0]["confidence"]
            top3 = body["digits"][0]["top3"]
            self.assertEqual(len(top3), 3)
            self.assertGreater(conf, 0.0)
            self.assertLessEqual(conf, 1.0)
            if pred == truth:
                hits += 1
            details.append(f"{fname}:T={truth}/P={pred}({conf:.2f})")
        print("Real single-digit BMP results:", f"{hits}/{len(labeled)}", "|", ", ".join(details))
        self.assertGreaterEqual(hits, 6, f"Low accuracy on real test BMPs: {details}")

    def test_05_model_full_card_and_legacy_endpoint_e2e(self) -> None:
        if not predictor.is_loaded:
            self.skipTest("No model weights loaded in server/models/")
        png_bytes = render_test_card_png("6222 0210 0112 3456 789")
        resp = self.client.post("/api/recognize/card", files={"file": ("card.png", png_bytes, "image/png")})
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertTrue(body["success"])
        self.assertEqual(body["digitCount"], 19)
        self.assertEqual(len(body["digits"]), 19)
        self.assertEqual(len(body["cardNumber"]), 19)
        self.assertIn("luhnValid", body)
        self.assertIn("issuer", body)
        self.assertTrue(body["stripImage"].startswith("data:image/png;base64,"))
        self.assertTrue(body["annotatedCardImage"].startswith("data:image/png;base64,"))
        print(
            f"Full-card E2E: predicted={body['formattedNumber']} (truth=6222 0210 0112 3456 789) "
            f"avg_conf={body['averageConfidence']:.4f} luhn={body['luhnValid']} latency={body['latencyMs']}ms"
        )

        r_leg = self.client.post("/recognition", files={"file": ("card.png", png_bytes, "image/png")})
        self.assertEqual(r_leg.status_code, 200, r_leg.text)
        leg = r_leg.json()
        self.assertTrue(leg["success"])
        self.assertEqual(leg["code"], 200)
        self.assertEqual(len(leg["data"]["charList"]), 19)
        self.assertEqual(leg["data"]["cardNumber"], body["cardNumber"])

    def test_06_dl_card_detector_standard_and_extreme_stress_e2e(self) -> None:
        if not card_detector.is_loaded:
            self.skipTest("DL card detector weights not loaded in server/models/")

        # 1) Standard 19-digit UnionPay via HTTP API in strict DL mode
        png_19 = render_test_card_png("6222 0210 0112 3456 789")
        resp = self.client.post(
            "/api/recognize/card?detector=dl",
            files={"file": ("dl_unionpay.png", png_19, "image/png")},
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertTrue(body["success"], body)
        self.assertEqual(body["detectorBackend"], "dl_unet_fpn")
        self.assertEqual(body["digitCount"], 19)
        self.assertIn("rawCardNumber", body)
        self.assertIn("autoCorrected", body)
        self.assertIn("modelRuntime", body)
        if predictor.is_loaded:
            self.assertEqual(body["cardNumber"], "6222021001123456789")

        # 2) Busy high-contrast geometric artwork behind numbers + split half-card dark shadow
        base_16 = cv2.imdecode(
            np.frombuffer(
                render_test_card_png("4532 0151 1283 0366", (29, 78, 216), (15, 118, 110), (248, 250, 252)),
                np.uint8,
            ),
            cv2.IMREAD_COLOR,
        )
        h, w = base_16.shape[:2]
        # Inject strong split half-shadow (left half 0.48x dark, right half 1.15x bright)
        xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
        shadow_ramp = 0.48 + 0.67 * xx
        split_shadow = np.clip(base_16.astype(np.float32) * shadow_ramp, 0, 255).astype(np.uint8)
        seg_sh = segment_bank_card(split_shadow, input_size=24, detector=card_detector, detector_mode="dl")
        self.assertEqual(seg_sh.detector_backend, "dl_unet_fpn")
        self.assertEqual(len(seg_sh.digits), 16, f"DL split-shadow: got {len(seg_sh.digits)}")

        # 3) Perspective-skewed card lying on a noisy patterned desk
        rng = np.random.default_rng(77)
        desk = np.full((660, 960, 3), 65, dtype=np.uint8)
        desk = np.clip(desk.astype(np.int32) + rng.integers(-14, 15, desk.shape), 0, 255).astype(np.uint8)
        desk[::24, :, :] = np.clip(desk[::24, :, :].astype(np.int32) + 28, 0, 255).astype(np.uint8)
        src_pts = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
        dst_pts = np.array([[155, 118], [790, 96], [820, 520], [130, 535]], dtype=np.float32)
        M_p = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(base_16, M_p, (960, 660))
        mask_q = np.zeros((660, 960), dtype=np.uint8)
        cv2.fillConvexPoly(mask_q, dst_pts.astype(np.int32), 255)
        desk[mask_q > 0] = warped[mask_q > 0]
        seg_desk = segment_bank_card(desk, input_size=24, detector=card_detector, detector_mode="dl")
        self.assertEqual(seg_desk.detector_backend, "dl_unet_fpn")
        self.assertEqual(len(seg_desk.digits), 16, f"DL perspective patterned desk: got {len(seg_desk.digits)}")

        # 4) Busy holographic/geometric graphic artwork BEHIND digits (where classical OpenCV fails)
        base_art = np.full((h, w, 3), (140, 68, 22), dtype=np.uint8)
        overlay = base_art.copy()
        for k in range(10):
            cv2.line(overlay, (k * 68, 0), (k * 68 + 150, h), (110, 175, 220), 6)
            cv2.circle(overlay, (75 + k * 62, 220), 34, (195, 125, 80), 4)
        art = cv2.addWeighted(base_art, 0.55, overlay, 0.45, 0)
        art_pil = Image.fromarray(cv2.cvtColor(art, cv2.COLOR_BGR2RGB))
        ad = ImageDraw.Draw(art_pil)
        ad.text((54, 52), "GRAPHIC BANK", fill=(248, 250, 252), font=_load_mono_font(22))
        ad.text((56, 224), "4532 0151 1283 0366", fill=(15, 20, 30), font=_load_mono_font(34))
        ad.text((54, 222), "4532 0151 1283 0366", fill=(248, 250, 252), font=_load_mono_font(34))
        ad.text((54, 326), "VALID THRU 12/29", fill=(248, 250, 252), font=_load_mono_font(15))
        art_bgr = cv2.cvtColor(np.array(art_pil), cv2.COLOR_RGB2BGR)
        seg_cv_art = segment_bank_card(art_bgr, input_size=24, detector=card_detector, detector_mode="opencv")
        seg_art = segment_bank_card(art_bgr, input_size=24, detector=card_detector, detector_mode="dl")
        self.assertEqual(seg_art.detector_backend, "dl_unet_fpn")
        self.assertEqual(len(seg_art.digits), 16, f"DL busy graphic card: got {len(seg_art.digits)} (OpenCV={len(seg_cv_art.digits)})")
        if predictor.is_loaded:
            got_art = "".join(p["digit"] for p in predictor.predict_batch([d.crop_rgb_24 for d in seg_art.digits]))
            self.assertEqual(got_art, "4532015112830366")
            print(f"Busy holographic card E2E: OpenCV={len(seg_cv_art.digits)} digits vs DL=16/16 EXACT ({got_art})")

        # 5) Pure blank non-card image -> must NOT hallucinate digits
        blank = np.full((300, 480, 3), 245, dtype=np.uint8)
        seg_blank = segment_bank_card(blank, input_size=24, detector=card_detector, detector_mode="dl")
        self.assertEqual(len(seg_blank.digits), 0, f"DL blank negative check: got {len(seg_blank.digits)}")


if __name__ == "__main__":
    unittest.main()
