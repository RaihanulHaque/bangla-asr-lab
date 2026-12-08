# Bangla ASR Lab — Bilingual Bangla+English ASR & Call Diarization

A local ONNX Runtime workbench and production engineering roadmap for **Bangla + English code-switched ASR**, **call-recording speaker diarization**, and **Bangladeshi regional dialect streaming ASR** (Dhaka, Sylhet, Noakhali, Barishal, Chittagong, etc.).

## What's Inside

1. **Local ONNX Inference + Web UI (`app.py`, `asr_engine.py`, `diarization_engine.py`, `cli.py`):**
   * **Indic-Transcribe-Core (INT4 ONNX)** (`kazuto098/indic-transcribe-core-int4-onnx`, ~668 MB)
   * **Indic-Transcribe-Flex / Mixed (4-bit ONNX)** (`harshrathod18/indic-speech-mixed-4bit-onnx`, ~701 MB) — native Bangla + English mixed-script output
   * **Strict Bangla + English Logit Masking** — restricts the 7,152-token multilingual vocabulary to **1,236** Bangla + English + punctuation tokens so other scripts (Hindi/Devanagari, Urdu, Tamil, etc.) can never leak into outputs
   * **NVIDIA Nemotron 3 Diarization (INT8 ONNX)** (`joosthel/Nemotron-3-Diarization-ONNX`, ~104 MB) — 8-speaker Sortformer for call recordings with timestamped speaker turns and click-to-seek playback
2. **Technical Documentation (`docs/`):**
   * [01 — Indic-Transcribe (Core & Flex) + Nemotron 3 Diarization](./docs/01-indic-transcribe-and-diarization.md) — Architecture (`canary-1b-v2`), prompt-controlled mixed mode, 4-bit quantization, logit masking, diarization pipeline, and licensing.
   * [02 — Production Streaming ASR with `nvidia/nemotron-3.5-asr-streaming-0.6b`](./docs/02-nemotron-3.5-streaming-finetuning.md) — Cache-aware FastConformer-RNNT fine-tuning requirements, joint Bangla+English tokenizer, hardware specs, open code-mixed & regional dialect datasets, and pseudo-labeling flywheel.

---

## Quickstart (Conda env: `ML`)

### 1. Install Dependencies
Requires `ffmpeg` on your system PATH and Python packages in your `ML` conda environment:
```bash
conda activate ML
pip install -r requirements.txt
```

### 2. Download Models (~1.5 GB total)
*(Skip this if `models/` is already populated.)*
```bash
conda run -n ML python download_models.py
```

### 3. Run the Web UI
```bash
conda run -n ML uvicorn app:app --host 0.0.0.0 --port 7860
```
Open **http://localhost:7860**:
* **Tab 1 — Single Clip Compare:** Record via mic or upload audio to compare **Core** vs **Flex/Mixed** side-by-side with **Strict Bangla + English Only** enabled.
* **Tab 2 — Call Recording + Speaker Diarization:** Upload any call recording (`.wav`, `.mp3`, `.m4a`, `.amr`, `.aac`, `.webm`, `.ogg`, `.flac`) to run **Nemotron 3 Diarization + Flex ASR** per speaker turn.

### 4. Run from CLI
```bash
conda run -n ML python cli.py path/to/audio.wav --lang bn --mode mixed --model both
```

---

## Project Structure

```text
bangla-asr-lab/
├── README.md
├── requirements.txt
├── download_models.py         # Downloads Core, Flex/Mixed, & Nemotron 3 Diarization ONNX models
├── asr_engine.py              # Unified ONNX ASR engine + strict Bangla/English logit masking
├── diarization_engine.py      # NVIDIA Nemotron 3 Diarization (INT8 ONNX) wrapper
├── app.py                     # FastAPI server (Single Clip + Call Diarization APIs)
├── cli.py                     # Terminal CLI for quick file benchmarking
├── static/
│   └── index.html             # Web UI with mic recorder, file upload, & clickable call transcript
├── docs/
│   ├── 01-indic-transcribe-and-diarization.md
│   └── 02-nemotron-3.5-streaming-finetuning.md
└── models/                    # Local ONNX model weights (gitignored)
```
