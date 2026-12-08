"""Download all required 4-bit / INT8 ONNX models into ./models/."""

from __future__ import annotations

from pathlib import Path
from huggingface_hub import snapshot_download

MODELS_DIR = Path(__file__).resolve().parent / "models"


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("1/3 Downloading Indic-Transcribe-Core (INT4 ONNX, ~668 MB)...")
    snapshot_download(
        repo_id="kazuto098/indic-transcribe-core-int4-onnx",
        local_dir=str(MODELS_DIR / "indic-transcribe-core-int4-onnx"),
    )

    print("2/3 Downloading Indic-Transcribe-Flex / Mixed (4-bit ONNX, ~701 MB)...")
    snapshot_download(
        repo_id="harshrathod18/indic-speech-mixed-4bit-onnx",
        local_dir=str(MODELS_DIR / "indic-speech-mixed-4bit-onnx"),
    )

    print("3/3 Downloading NVIDIA Nemotron 3 Diarization (INT8 ONNX, ~104 MB)...")
    snapshot_download(
        repo_id="joosthel/Nemotron-3-Diarization-ONNX",
        local_dir=str(MODELS_DIR / "nemotron-3-diarization-onnx"),
        allow_patterns=[
            "model.int8.onnx",
            "preprocessor_core.onnx",
            "constants.npz",
            "diarize.py",
            "LICENSE",
            "NOTICE",
            "README.md",
        ],
    )

    print("\nAll models downloaded successfully into:", MODELS_DIR)


if __name__ == "__main__":
    main()
