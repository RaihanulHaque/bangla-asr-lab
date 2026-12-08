# 1. Indic-Transcribe (Core & Flex) + NVIDIA Nemotron 3 Diarization

Technical reference for the local ONNX Runtime Bangla + English ASR and Call Diarization stack in this repository.

---

## 1. Indic-Transcribe Core & Flex Overview

Built by **Bodhan AI** & **AI4Bharat (IIT Madras)** in collaboration with **NVIDIA** using the **NVIDIA NeMo** framework.

| Variant | Official Base Repo | Local 4-bit ONNX Repo | Size (ONNX) | Best For |
|---|---|---|---|---|
| **Core** | `bodhan-ai/indic-transcribe-core` | `kazuto098/indic-transcribe-core-int4-onnx` | ~668 MB | High-accuracy **native Bengali script** transcription (25 Indic languages + English) |
| **Flex (Mixed)** | `bodhan-ai/indic-transcribe-flex` | `harshrathod18/indic-speech-mixed-4bit-onnx` | ~701 MB | **Bangla + English code-mixing** (Bengali words in Bengali script, English words/digits in Latin script) across 27 Indic languages + English |

### Parent Model & Pretraining Pedigree
* **Parent Architecture:** Fine-tuned from **NVIDIA Canary (`nvidia/canary-1b-v2`)** (`EncDecMultiTaskModel`).
* **Upstream Pretraining:** NVIDIA pretrained `canary-1b-v2` on **~1.7 million hours** of multilingual speech (Granary + NeMo ASR Set 3.0), giving it strong acoustic representations and English mastery before Indic adaptation.
* **Indic Post-Training:** AI4Bharat / Bodhan AI adapted the encoder–decoder to Indian languages using South Asian speech corpora (including *IndicVoices* and conversational/code-mixed speech).

---

## 2. Model Architecture (~1.22B Parameters)

* **Audio Frontend:**
  * Input: `16 kHz` mono float32 waveform (up to 30 seconds per window; `asr_engine.py` auto-chunks longer clips into 28-second segments).
  * Pre-emphasis `0.97`, 512-point STFT (400-sample Hann window, 160-sample hop = 10 ms/frame), **128-bin log-mel spectrogram** with per-utterance mean/std normalization.
* **Encoder — 32-Layer FastConformer:**
  * `d_model = 1024`, 8 attention heads, `d_ffn = 4096`.
  * **8× depthwise-separable convolutional subsampling** (10 ms mel frames → 80 ms encoder frames). This produces **4× fewer frames** than Whisper (which only downsamples 2×), making CPU/GPU inference dramatically faster.
* **Decoder — 24-Layer Autoregressive Transformer:**
  * 24 layers, 8 attention heads × 128 head-dim (`d_model = 1024`), `d_ffn = 4096`.
  * Uses **KV-caching** (`past_k`, `past_v` shape `[P, 24, 8, 128]`) and **cross-attention** over encoder outputs (`cross_k`, `cross_v` computed once per utterance).
* **Tokenizer — Unified 7,152-Token SentencePiece:**
  * `1,152` special/control tokens + `6,000` multilingual subwords across 27 Indian scripts + Latin/English.

---

## 3. Prompt-Controlled Output Modes (`native` / `mixed` / `romanized`)

Rather than training separate models per output style, the Canary decoder takes a **10-token prompt prefix** before generating text:

```text
[7, 4, 18, <src_lang>, <tgt_lang>, 5, <mixed_slot>, <romanize_slot>, 13, 15]
```

For Bengali (`bn`, language token `42`):
* **Native (`mode="native"`):** `[7, 4, 18, 42, 42, 5, 9, 11, 13, 15]` → Pure Bengali script (*"অফিসে মিটিং আছে"*).
* **Mixed (`mode="mixed"`):** Slot 6 flips `9 → 8` (`itn_id`) → Bangla words in Bengali script, English words/digits in Latin script (*"office-এ meeting আছে"*).
* **Romanized (`mode="romanized"`):** Slot 7 flips `11 → 10` (`romanized_id`) → Latin/Banglish output.

---

## 4. 4-Bit Quantization & Strict Bangla + English Logit Masking

### Why 4-Bit ONNX Is Fast on CPU
* Original FP32 checkpoint: **~4.9 GB** (~2.4 GB BF16).
* 4-bit weight-only quantization (`MatMulNBits`, block size 128) shrinks weights to **~700 MB** while keeping activations in FP32.
* On CPU, autoregressive decoding is memory-bandwidth bound—cutting weight reads ~7× delivers **~6–8× faster-than-real-time** inference (`RTF ~0.12–0.17`) with negligible WER loss.

### Guaranteeing Bangla + English Only (`strict_bn_en=True`)
Because the multilingual vocabulary contains 25+ scripts, noisy phone audio or Hindi/Urdu loanwords can occasionally cause the decoder to emit Devanagari or other scripts.

In `asr_engine.py`, `build_bn_en_mask()` precomputes a boolean mask over the 7,152-token vocabulary:
* **Allowed (`1,236` tokens):**
  * Bengali Unicode block (`\u0980–\u09FF`)
  * Bengali danda (`।`, `॥`) and Zero-Width Joiners (`\u200c`, `\u200d` — required for Bengali conjuncts)
  * Basic Latin English letters (`A-Z`, `a-z`), digits (`0-9`), whitespace, and standard punctuation
  * `EOS` / `PAD` stop tokens
* **Masked to `-1e9` (`5,916` tokens):** All Devanagari, Tamil, Telugu, Gujarati, Urdu/Arabic, and other non-Bangla/English tokens.

This makes non-Bangla/English script leakage **mathematically impossible** with zero speed overhead.

---

## 5. Call Recording Diarization: NVIDIA Nemotron 3 Diarization

* **Model:** `joosthel/Nemotron-3-Diarization-ONNX` (`model.int8.onnx` + `preprocessor_core.onnx`, **~104 MB total**), an INT8 ONNX export of NVIDIA's **Nemotron 3 Diarization** (100M-parameter 8-speaker Sortformer).
* **Architecture:** Uses an **Arrival-Order Speaker Cache (AOSC)** and **FIFO buffer** to track up to **8 simultaneous speakers** consistently across long recordings in bounded memory.
* **Performance:** Pure `numpy` + `onnxruntime` CPU execution (~0.08s for 3s of audio).
* **Call Pipeline (`diarization_engine.py` + `app.py`):**
  1. Decode any call format (`.wav`, `.mp3`, `.m4a`, `.amr`, `.aac`, `.webm`, `.ogg`, `.flac`) to 16 kHz mono float32 via `ffmpeg`.
  2. Run Nemotron 3 Diarization → frame-level speaker probabilities → thresholded turns.
  3. **Post-processing:** Drop `< 0.15s` blips, merge same-speaker pauses `<= 0.70s`, drop leftover turns `< 0.30s`, and pad each slice by `±0.12s` so word onsets/endings aren't clipped.
  4. Transcribe each speaker turn with **Indic-Transcribe-Flex (Mixed)** + **Strict Bangla+English Masking**.

---

## 6. Licensing & Production Caveats

| Component | License | Commercial API / Hosting Note |
|---|---|---|
| `Indic-Transcribe Core & Flex` | **Indic Open Model License v1.0** | Free for research, on-device, and internal use. **Hosting as a third-party commercial API requires written approval from Bodhan AI.** |
| `nvidia/canary-1b-v2` (upstream base) | **CC-BY-4.0** | Commercially permissive with attribution. |
| `Nemotron 3 Diarization` (ONNX port) | **OpenMDW-1.1** | Commercially permissive. |

> **Latency Note:** Because Indic-Transcribe uses a 24-layer Transformer AED decoder, it is built for **offline / call-recording** or **VAD-chunked (~0.5–1.5s latency)** use cases. For true **sub-200ms real-time streaming** with full commercial ownership, see [02-nemotron-3.5-streaming-finetuning.md](./02-nemotron-3.5-streaming-finetuning.md).
