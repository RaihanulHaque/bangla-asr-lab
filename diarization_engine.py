"""NVIDIA Nemotron 3 Diarization (INT8 ONNX) wrapper for call-recording speaker segmentation."""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from typing import Any

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DIAR_DIR = BASE_DIR / "models" / "nemotron-3-diarization-onnx"
SAMPLE_RATE = 16_000


class NemotronDiarizer:
    """Wrapper around joosthel/Nemotron-3-Diarization-ONNX (model.int8.onnx)."""

    name = "NVIDIA Nemotron 3 Diarization (INT8 ONNX)"

    def __init__(self, model_dir: Path = DIAR_DIR, threads: int | None = None) -> None:
        self.model_dir = Path(model_dir)
        script_path = self.model_dir / "diarize.py"
        if not script_path.exists():
            raise FileNotFoundError(f"Nemotron 3 Diarization not found at {self.model_dir}")

        spec = importlib.util.spec_from_file_location("nemotron_diarize", str(script_path))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self._mod = mod
        self._diarizer = mod.OnnxDiarizer(
            onnx_dir=self.model_dir,
            threads=threads,
            model_filename="model.int8.onnx",
        )

    def diarize(
        self,
        audio: np.ndarray,
        threshold: float = 0.5,
        min_turn_sec: float = 0.30,
        merge_gap_sec: float = 0.70,
    ) -> dict[str, Any]:
        """Run Nemotron 3 Diarization on 16 kHz mono float32 audio and return clean merged speaker turns."""
        t0 = time.perf_counter()
        probs = self._diarizer.diarize(audio, sample_rate=SAMPLE_RATE)
        raw_segments = self._mod.extract_speaker_dict(probs, threshold=threshold)
        elapsed = time.perf_counter() - t0

        # Filter tiny blips and merge short pauses by the same speaker
        merged: list[dict[str, Any]] = []
        for seg in raw_segments:
            start = float(seg["Start"])
            end = float(seg["End"])
            spk = int(seg["Speaker"])
            if end - start < 0.15:
                continue
            if merged and merged[-1]["raw_speaker"] == spk and (start - merged[-1]["end"]) <= merge_gap_sec:
                merged[-1]["end"] = max(merged[-1]["end"], end)
            else:
                merged.append({"start": start, "end": end, "raw_speaker": spk})

        # Drop very short leftover segments & normalize speaker labels in order of appearance
        speaker_map: dict[int, int] = {}
        turns: list[dict[str, Any]] = []
        for seg in merged:
            if (seg["end"] - seg["start"]) < min_turn_sec:
                continue
            raw_spk = seg["raw_speaker"]
            if raw_spk not in speaker_map:
                speaker_map[raw_spk] = len(speaker_map) + 1
            turns.append(
                {
                    "speaker_id": speaker_map[raw_spk],
                    "speaker": f"Speaker {speaker_map[raw_spk]}",
                    "start": round(seg["start"], 2),
                    "end": round(seg["end"], 2),
                }
            )

        return {
            "model": self.name,
            "num_speakers": len(speaker_map),
            "diarize_sec": round(elapsed, 2),
            "turns": turns,
        }
