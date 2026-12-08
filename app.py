"""FastAPI web server for:
1. Side-by-side Indic-Transcribe Core vs Flex/Mixed ONNX testing (with strict Bangla+English masking)
2. Call-recording Speaker Diarization (NVIDIA Nemotron 3 INT8 ONNX) + per-turn transcription
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from asr_engine import CoreASR, FlexMixedASR, SAMPLE_RATE, load_audio_bytes
from diarization_engine import NemotronDiarizer

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Indic-Transcribe Bangla + English & Call Diarization Tester")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_lock = threading.Lock()
_models: dict[str, Any] = {"core": None, "flex": None, "diar": None}


def get_core() -> CoreASR:
    if _models["core"] is None:
        _models["core"] = CoreASR()
    return _models["core"]


def get_flex() -> FlexMixedASR:
    if _models["flex"] is None:
        _models["flex"] = FlexMixedASR()
    return _models["flex"]


def get_diarizer() -> NemotronDiarizer:
    if _models["diar"] is None:
        _models["diar"] = NemotronDiarizer()
    return _models["diar"]


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/status")
def status() -> dict[str, Any]:
    return {
        "core_loaded": _models["core"] is not None,
        "flex_loaded": _models["flex"] is not None,
        "diar_loaded": _models["diar"] is not None,
    }


@app.post("/api/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    lang: str = Form("bn"),
    mode: str = Form("mixed"),
    target: str = Form("both"),
    strict_bn_en: bool = Form(True),
) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded audio is empty.")

    try:
        audio = load_audio_bytes(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode audio: {exc}") from exc

    results: dict[str, Any] = {}
    with _lock:
        if target in ("both", "core"):
            try:
                results["core"] = get_core().transcribe(
                    audio, lang=lang, mode=mode, strict_bn_en=strict_bn_en
                )
            except Exception as exc:
                results["core"] = {"error": str(exc)}

        if target in ("both", "flex"):
            try:
                results["flex"] = get_flex().transcribe(
                    audio, lang=lang, mode=mode, strict_bn_en=strict_bn_en
                )
            except Exception as exc:
                results["flex"] = {"error": str(exc)}

    return {
        "filename": file.filename or "recording",
        "lang": lang,
        "mode": mode,
        "strict_bn_en": strict_bn_en,
        "audio_sec": round(len(audio) / float(SAMPLE_RATE), 2),
        "results": results,
    }


@app.post("/api/diarize_transcribe")
async def diarize_transcribe(
    file: UploadFile = File(...),
    lang: str = Form("bn"),
    mode: str = Form("mixed"),
    asr_model: str = Form("flex"),
    strict_bn_en: bool = Form(True),
    threshold: float = Form(0.5),
) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded call recording is empty.")

    try:
        audio = load_audio_bytes(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode audio: {exc}") from exc

    duration = len(audio) / float(SAMPLE_RATE)
    pad_samples = int(0.12 * SAMPLE_RATE)

    with _lock:
        try:
            diar_out = get_diarizer().diarize(audio, threshold=threshold)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Diarization failed: {exc}") from exc

        asr = get_flex() if asr_model == "flex" else get_core()
        asr_t0 = time.perf_counter()
        conversation: list[dict[str, Any]] = []

        for turn in diar_out["turns"]:
            s_idx = max(0, int(turn["start"] * SAMPLE_RATE) - pad_samples)
            e_idx = min(len(audio), int(turn["end"] * SAMPLE_RATE) + pad_samples)
            clip = audio[s_idx:e_idx]
            if clip.size < int(0.15 * SAMPLE_RATE):
                continue
            res = asr.transcribe(clip, lang=lang, mode=mode, strict_bn_en=strict_bn_en)
            text = res["text"].strip()
            if not text:
                continue
            conversation.append(
                {
                    "speaker_id": turn["speaker_id"],
                    "speaker": turn["speaker"],
                    "start": turn["start"],
                    "end": turn["end"],
                    "text": text,
                }
            )
        asr_sec = round(time.perf_counter() - asr_t0, 2)

    return {
        "filename": file.filename or "call_recording",
        "audio_sec": round(duration, 2),
        "num_speakers": diar_out["num_speakers"],
        "diarize_sec": diar_out["diarize_sec"],
        "asr_sec": asr_sec,
        "asr_model": asr.name,
        "strict_bn_en": strict_bn_en,
        "turns": conversation,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=7860, reload=False)
