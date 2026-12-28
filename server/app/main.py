"""FastAPI entrypoint for BankCardRecognition v2 inference server."""

from __future__ import annotations

import time
from typing import Any, Dict

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .card_detector import CardNumberDetector
from .card_meta import detect_issuer, format_card_number, luhn_autocorrect, luhn_check
from .card_segmenter import decode_upload_image, prepare_single_digit, segment_bank_card
from .config import get_settings
from .predictor import DigitPredictor


settings = get_settings()
predictor = DigitPredictor(settings.model_path, use_tta=settings.use_tta)
card_detector = CardNumberDetector(settings.detector_path, strip_model_path=settings.strip_detector_path)

app = FastAPI(
    title="BankCardRecognition API",
    version="2.2.0",
    description="Cross-platform ONNX/TF2 Deep-Learning Card Detector + Spatial CNN bank card recognition service.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _read_image_bytes(file: UploadFile) -> bytes:
    if not file.content_type or not file.content_type.startswith("image/"):
        filename = (file.filename or "").lower()
        if not filename.endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
            raise HTTPException(status_code=400, detail="仅支持 JPG、PNG、BMP、WebP 格式图片。")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="上传文件为空。")
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="图片过大，请上传 10MB 以内的图片。")
    return data


@app.get("/api/health")
def health() -> Dict[str, Any]:
    active_detector = (
        "dl_unet_fpn"
        if (settings.detector_mode != "opencv" and card_detector.is_loaded)
        else "opencv_classic"
    )
    return {
        "status": "ok",
        "version": "2.2.0",
        "modelLoaded": predictor.is_loaded,
        "modelPath": str(predictor.model_path) if predictor.model_path else None,
        "modelRuntime": predictor.runtime_backend,
        "ttaEnabled": predictor.use_tta,
        "luhnAutocorrectEnabled": settings.use_luhn_autocorrect,
        "loadError": predictor.load_error,
        "detectorLoaded": card_detector.is_loaded,
        "detectorPath": str(card_detector.model_path) if card_detector.model_path else None,
        "detectorBackend": active_detector,
        "detectorRuntime": card_detector.runtime_backend,
        "stripDetectorLoaded": card_detector.is_strip_loaded,
        "detectorLoadError": card_detector.load_error,
    }


@app.post("/api/recognize/card")
async def recognize_card(
    file: UploadFile = File(...),
    detector: str | None = Query(default=None, description="auto | dl | opencv"),
    autocorrect: bool | None = Query(default=None, description="Enable Luhn Top-K auto-correction"),
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    raw = await _read_image_bytes(file)
    try:
        img_bgr = decode_upload_image(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    mode = (
        detector.lower()
        if isinstance(detector, str) and detector.lower() in {"auto", "dl", "opencv"}
        else settings.detector_mode
    )
    seg = segment_bank_card(
        img_bgr,
        input_size=settings.input_size,
        detector=card_detector,
        detector_mode=mode,
    )
    if not seg.digits:
        return {
            "success": False,
            "mode": "card",
            "detectorBackend": seg.detector_backend,
            "message": "未能检测到清晰的银行卡号区域，请确保卡面水平、光线充足且无强反光。",
            "annotatedCardImage": seg.annotated_card_base64,
            "latencyMs": round((time.perf_counter() - t0) * 1000, 1),
        }

    try:
        preds = predictor.predict_batch([d.crop_rgb_24 for d in seg.digits])
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    raw_card_number = "".join(p["digit"] for p in preds)
    do_autocorrect = autocorrect if isinstance(autocorrect, bool) else settings.use_luhn_autocorrect
    if do_autocorrect:
        card_number, corrected_indices, was_corrected = luhn_autocorrect(preds)
    else:
        card_number, corrected_indices, was_corrected = raw_card_number, [], False

    corrected_set = set(corrected_indices)
    digit_items = []
    for idx, (seg_d, pred) in enumerate(zip(seg.digits, preds)):
        final_digit = card_number[idx] if idx < len(card_number) else pred["digit"]
        is_fixed = idx in corrected_set and final_digit != pred["digit"]
        eff_conf = pred["confidence"]
        if is_fixed:
            for cand in pred["top3"]:
                if cand["digit"] == final_digit:
                    eff_conf = cand["confidence"]
                    break
        digit_items.append(
            {
                "index": idx,
                "digit": final_digit,
                "rawDigit": pred["digit"],
                "autoCorrected": is_fixed,
                "confidence": eff_conf,
                "top3": pred["top3"],
                "bbox": list(seg_d.bbox),
                "cropImage": seg_d.crop_base64,
            }
        )

    avg_conf = sum(d["confidence"] for d in digit_items) / max(len(digit_items), 1)
    return {
        "success": True,
        "mode": "card",
        "detectorBackend": seg.detector_backend,
        "modelRuntime": predictor.runtime_backend,
        "detectorRuntime": card_detector.runtime_backend if seg.detector_backend == "dl_unet_fpn" else None,
        "ttaEnabled": predictor.use_tta,
        "cardNumber": card_number,
        "rawCardNumber": raw_card_number,
        "autoCorrected": was_corrected,
        "autoCorrectedIndices": corrected_indices,
        "formattedNumber": format_card_number(card_number),
        "luhnValid": luhn_check(card_number),
        "issuer": detect_issuer(card_number),
        "averageConfidence": round(avg_conf, 4),
        "digitCount": len(digit_items),
        "digits": digit_items,
        "stripImage": seg.strip_base64,
        "annotatedCardImage": seg.annotated_card_base64,
        "latencyMs": round((time.perf_counter() - t0) * 1000, 1),
    }


@app.post("/api/recognize/digit")
async def recognize_digit(file: UploadFile = File(...)) -> Dict[str, Any]:
    t0 = time.perf_counter()
    raw = await _read_image_bytes(file)
    try:
        img_bgr = decode_upload_image(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    seg_d = prepare_single_digit(img_bgr, size=settings.input_size)
    try:
        pred = predictor.predict_batch([seg_d.crop_rgb_24])[0]
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "success": True,
        "mode": "digit",
        "cardNumber": pred["digit"],
        "formattedNumber": pred["digit"],
        "luhnValid": None,
        "issuer": {"code": "single", "name": "单字符测试模式", "en": "Single Digit"},
        "averageConfidence": pred["confidence"],
        "digitCount": 1,
        "digits": [
            {
                "index": 0,
                "digit": pred["digit"],
                "confidence": pred["confidence"],
                "top3": pred["top3"],
                "bbox": list(seg_d.bbox),
                "cropImage": seg_d.crop_base64,
            }
        ],
        "stripImage": seg_d.crop_base64,
        "annotatedCardImage": seg_d.crop_base64,
        "latencyMs": round((time.perf_counter() - t0) * 1000, 1),
    }


@app.post("/recognition")
async def legacy_recognition(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Backward-compatible endpoint matching the 2019 Spring Boot JSON contract."""
    res = await recognize_card(file, detector=None, autocorrect=None)
    if not res.get("success"):
        return {"success": False, "code": 500805, "message": res.get("message", "识别失败"), "data": {}}
    char_list = [
        {item["digit"]: str(int(item["confidence"] * 100))}
        for item in res["digits"]
    ]
    return {
        "success": True,
        "code": 200,
        "message": "成功",
        "data": {
            "charList": char_list,
            "cardNumber": res["cardNumber"],
            "stripImage": res["stripImage"],
        },
    }
