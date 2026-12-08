"""Unified ONNX Runtime inference engine for:
1. kazuto098/indic-transcribe-core-int4-onnx (Indic-Transcribe-Core INT4)
2. harshrathod18/indic-speech-mixed-4bit-onnx (Indic-Transcribe-Flex / Mixed 4-bit)

Includes strict Bangla + English logit masking so the multilingual decoder
can never emit other scripts (e.g., Devanagari/Hindi, Tamil, Urdu).
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
CORE_DIR = MODELS_DIR / "indic-transcribe-core-int4-onnx"
FLEX_DIR = MODELS_DIR / "indic-speech-mixed-4bit-onnx"

SAMPLE_RATE = 16_000
MAX_CHUNK_SECONDS = 28  # Safe margin under the 30s model window

_ALLOWED_ASCII_PUNCT = set(" .,?!'\"-:;()/%&+@#$[]_–—’‘“”\t\n")
_ALLOWED_EXTRA_CHARS = {
    "\u0964",  # Bengali danda ।
    "\u0965",  # Double danda ॥
    "\u200c",  # ZWNJ (needed for Bengali conjuncts)
    "\u200d",  # ZWJ (needed for Bengali conjuncts)
}


def _is_bn_en_char(ch: str) -> bool:
    cp = ord(ch)
    if 0x0980 <= cp <= 0x09FF:  # Bengali Unicode block
        return True
    if ("A" <= ch <= "Z") or ("a" <= ch <= "z") or ("0" <= ch <= "9"):
        return True
    if ch in _ALLOWED_ASCII_PUNCT or ch in _ALLOWED_EXTRA_CHARS:
        return True
    return False


def build_bn_en_mask(vocab: list[str], first_text_id: int, stop_ids: set[int]) -> np.ndarray:
    """Return a boolean mask [vocab_size] allowing ONLY Bangla, English, digits, punctuation, and stop tokens."""
    mask = np.zeros(len(vocab), dtype=bool)
    for idx in stop_ids:
        if 0 <= idx < len(vocab):
            mask[idx] = True
    for idx in range(first_text_id, len(vocab)):
        piece = vocab[idx].replace("▁", "")
        if not piece or all(_is_bn_en_char(ch) for ch in piece):
            mask[idx] = True
    return mask


def _repeats(ids: list[int], times: int = 3, max_ngram: int = 8) -> bool:
    """Stop greedy decoding if an n-gram repeats 3x consecutively."""
    for n in range(1, max_ngram + 1):
        if len(ids) >= n * times and all(
            ids[-n * (k + 1) : len(ids) - n * k] == ids[-n:] for k in range(1, times)
        ):
            del ids[len(ids) - n * (times - 1) :]
            return True
    return False


def load_audio_bytes(data: bytes) -> np.ndarray:
    """Decode any audio format (wav/mp3/webm/m4a/ogg/flac) to 16 kHz mono float32 via ffmpeg."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, input=data, capture_output=True, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed to decode audio: {err}")
    audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if audio.size == 0:
        raise ValueError("Decoded audio is empty (0 samples).")
    return audio


def load_audio_file(path: str | Path) -> np.ndarray:
    """Load any local audio file to 16 kHz mono float32."""
    return load_audio_bytes(Path(path).read_bytes())


def chunk_audio(audio: np.ndarray, max_sec: int = MAX_CHUNK_SECONDS) -> list[np.ndarray]:
    """Split audio longer than max_sec into chunks to stay within the 30s window."""
    max_samples = max_sec * SAMPLE_RATE
    if audio.size <= max_samples:
        return [audio]
    chunks = []
    for start in range(0, audio.size, max_samples):
        chunk = audio[start : start + max_samples]
        if chunk.size >= int(0.2 * SAMPLE_RATE):
            chunks.append(chunk)
    return chunks or [audio[:max_samples]]


class CoreASR:
    """Wrapper around kazuto098/indic-transcribe-core-int4-onnx with optional Bangla+English masking."""

    name = "Indic-Transcribe-Core (INT4 ONNX)"
    repo_id = "kazuto098/indic-transcribe-core-int4-onnx"

    def __init__(self, model_dir: Path = CORE_DIR, threads: int | None = None) -> None:
        self.model_dir = Path(model_dir)
        inf_path = self.model_dir / "inference.py"
        if not inf_path.exists():
            raise FileNotFoundError(f"Core model not found at {self.model_dir}")

        spec = importlib.util.spec_from_file_location("core_inference", str(inf_path))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self._model = mod.IndicTranscribeONNX(folder=self.model_dir, threads=threads, device="cpu")
        self.languages = sorted(self._model.prompts.keys())

        stop_ids = {
            self._model.ids["eos"],
            self._model.ids["pad"],
            self._model.ids["nospeech"],
        }
        self._bn_en_mask = build_bn_en_mask(
            self._model.vocab,
            self._model.ids["first_text_id"],
            stop_ids,
        )

    def _transcribe_chunk(
        self, audio: np.ndarray, lang: str, mode: str, strict_bn_en: bool
    ) -> str:
        if not strict_bn_en:
            return self._model.transcribe(audio, lang=lang, mode=mode)["text"]

        if audio.size < SAMPLE_RATE:
            padded = np.zeros(SAMPLE_RATE, dtype=np.float32)
            off = (SAMPLE_RATE - audio.size) // 2
            padded[off : off + audio.size] = audio
            audio = padded

        (hidden,) = self._model.encoder.run(None, {"feats": self._model.frontend(audio)})
        (cross_kv,) = self._model.cross.run(None, {"hidden": hidden})

        feed = np.asarray([self._model.prompts[lang][mode]], dtype=np.int64)
        past = np.zeros((24, 2, 8, 0, 128), dtype=np.float32)
        limit = hidden.shape[1] + 10
        stop = {self._model.ids["eos"], self._model.ids["pad"], self._model.ids["nospeech"]}
        text_ids: list[int] = []

        for _ in range(limit):
            logits, past = self._model.decoder.run(
                None, {"input_ids": feed, "past_kv": past, "cross_kv": cross_kv}
            )
            step = np.where(self._bn_en_mask, logits[0], -1e9)
            next_id = int(step.argmax())
            if next_id in stop or past.shape[3] >= 1000:
                break
            text_ids.append(next_id)
            if _repeats(text_ids):
                break
            feed = np.asarray([[next_id]], dtype=np.int64)
        return self._model.detokenize(text_ids)

    def transcribe(
        self,
        audio: np.ndarray,
        lang: str = "bn",
        mode: str = "mixed",
        strict_bn_en: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        chunks = chunk_audio(audio)
        texts = []
        for chunk in chunks:
            txt = self._transcribe_chunk(chunk, lang=lang, mode=mode, strict_bn_en=strict_bn_en)
            if txt:
                texts.append(txt)
        elapsed = time.perf_counter() - t0
        duration = audio.size / SAMPLE_RATE
        return {
            "model": self.name,
            "repo_id": self.repo_id,
            "text": " ".join(texts).strip(),
            "lang": lang,
            "mode": mode,
            "strict_bn_en": strict_bn_en,
            "audio_sec": round(duration, 2),
            "infer_sec": round(elapsed, 2),
            "rtf": round(elapsed / max(duration, 1e-6), 3),
        }


class FlexMixedASR:
    """Inference engine for harshrathod18/indic-speech-mixed-4bit-onnx with Bangla+English masking."""

    name = "Indic-Transcribe-Flex / Mixed (4-bit ONNX)"
    repo_id = "harshrathod18/indic-speech-mixed-4bit-onnx"

    def __init__(self, model_dir: Path = FLEX_DIR, threads: int | None = None) -> None:
        self.model_dir = Path(model_dir)
        enc_path = self.model_dir / "encoder.onnx"
        dec_path = self.model_dir / "decoder.onnx"
        tok_path = self.model_dir / "tokenizer.json"
        if not (enc_path.exists() and dec_path.exists() and tok_path.exists()):
            raise FileNotFoundError(f"Flex/Mixed model files missing in {self.model_dir}")

        def make_opts(spin: bool) -> ort.SessionOptions:
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if threads:
                opts.intra_op_num_threads = threads
            opts.add_session_config_entry("session.intra_op.allow_spinning", "1" if spin else "0")
            return opts

        providers = ["CPUExecutionProvider"]
        self.encoder = ort.InferenceSession(str(enc_path), make_opts(False), providers=providers)
        self.decoder = ort.InferenceSession(str(dec_path), make_opts(True), providers=providers)

        self.enc_in_name = self.encoder.get_inputs()[0].name

        tok = json.loads(tok_path.read_text(encoding="utf-8"))
        self.pieces: list[str] = tok["pieces"]
        self.special_count: int = int(tok["special_count"])
        self.eos_id: int = int(tok["eos_id"])
        self.pad_id: int = int(tok["pad_id"])
        self.itn_id: int = int(tok["itn_id"])
        self.romanized_id: int = int(tok["romanized_id"])
        self.prompts: dict[str, list[int]] = tok["prompts"]
        self.languages = sorted(self.prompts.keys())

        self._bn_en_mask = build_bn_en_mask(
            self.pieces,
            self.special_count,
            {self.eos_id, self.pad_id},
        )

    def _build_prompt(self, lang: str, mode: str) -> list[int]:
        if lang not in self.prompts:
            raise ValueError(f"Unsupported language '{lang}'. Available: {self.languages}")
        prompt = list(self.prompts[lang])
        if mode == "mixed":
            prompt[6] = self.itn_id
        elif mode == "romanized":
            prompt[7] = self.romanized_id
        elif mode != "native":
            raise ValueError(f"Unsupported mode '{mode}'. Choose native, mixed, or romanized.")
        return prompt

    def _detokenize(self, ids: list[int]) -> str:
        return "".join(
            self.pieces[i] for i in ids if self.special_count <= i < len(self.pieces)
        ).replace("▁", " ").strip()

    def _transcribe_chunk(
        self, audio: np.ndarray, lang: str, mode: str, strict_bn_en: bool
    ) -> str:
        if audio.size < SAMPLE_RATE:
            padded = np.zeros(SAMPLE_RATE, dtype=np.float32)
            off = (SAMPLE_RATE - audio.size) // 2
            padded[off : off + audio.size] = audio
            audio = padded

        audio_in = audio[None, :].astype(np.float32)
        enc_outs = self.encoder.run(None, {self.enc_in_name: audio_in})
        cross_k, cross_v = enc_outs[0], enc_outs[1]

        prompt = self._build_prompt(lang, mode)
        feed = np.asarray([prompt], dtype=np.int64)
        past_k = np.zeros((0, 24, 8, 128), dtype=np.float32)
        past_v = np.zeros((0, 24, 8, 128), dtype=np.float32)

        frames = int(cross_k.shape[2])
        limit = max(64, frames + 10)
        stop_ids = {self.eos_id, self.pad_id}
        text_ids: list[int] = []

        for _ in range(limit):
            dec_inputs = {
                "input_ids": feed,
                "past_k": past_k,
                "past_v": past_v,
                "cross_k": cross_k,
                "cross_v": cross_v,
            }
            logits, new_k, new_v = self.decoder.run(None, dec_inputs)
            past_k = np.concatenate([past_k, new_k], axis=0)
            past_v = np.concatenate([past_v, new_v], axis=0)

            step = np.where(self._bn_en_mask, logits[0], -1e9) if strict_bn_en else logits[0]
            next_id = int(np.argmax(step))
            if next_id in stop_ids or past_k.shape[0] >= 1000:
                break
            text_ids.append(next_id)
            if _repeats(text_ids):
                break
            feed = np.asarray([[next_id]], dtype=np.int64)

        return self._detokenize(text_ids)

    def transcribe(
        self,
        audio: np.ndarray,
        lang: str = "bn",
        mode: str = "mixed",
        strict_bn_en: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        chunks = chunk_audio(audio)
        texts = []
        for chunk in chunks:
            txt = self._transcribe_chunk(chunk, lang=lang, mode=mode, strict_bn_en=strict_bn_en)
            if txt:
                texts.append(txt)
        elapsed = time.perf_counter() - t0
        duration = audio.size / SAMPLE_RATE
        return {
            "model": self.name,
            "repo_id": self.repo_id,
            "text": " ".join(texts).strip(),
            "lang": lang,
            "mode": mode,
            "strict_bn_en": strict_bn_en,
            "audio_sec": round(duration, 2),
            "infer_sec": round(elapsed, 2),
            "rtf": round(elapsed / max(duration, 1e-6), 3),
        }
