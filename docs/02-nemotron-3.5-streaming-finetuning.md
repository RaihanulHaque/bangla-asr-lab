# 2. Production Streaming ASR Roadmap: Fine-Tuning `nvidia/nemotron-3.5-asr-streaming-0.6b` for Bangla + English & Regional Dialects

Technical blueprint for building a commercially unrestricted, low-latency (**sub-200ms**) streaming ASR model tailored for **Bangladeshi Bangla + English code-switching** and **regional dialects** (Sylheti, Noakhali, Barishal, Chittagong, Rangpur, etc.).

---

## 1. Model Overview: `nvidia/nemotron-3.5-asr-streaming-0.6b`

| Property | Details |
|---|---|
| **Hugging Face Repo** | `nvidia/nemotron-3.5-asr-streaming-0.6b` |
| **Framework** | NVIDIA NeMo (`nemo_toolkit[asr]`) |
| **Architecture** | **Cache-Aware Streaming FastConformer-RNNT** (~600M parameters) |
| **License** | **`OpenMDW-1.1`** (commercially permissive — no third-party API hosting restriction) |
| **Pretrained Languages** | 35+ languages (English, Hindi, Arabic, European, East Asian, etc.) |
| **Bengali (`bn`) Support Out of the Box?** | **No** — requires vocabulary replacement (`change_vocabulary`) + fine-tuning |

### Why It Is the Ideal Streaming Base for Bangla + English
1. **True Cache-Aware Streaming (KV-Cache + Conv Cache):**
   * Standard Conformers are bidirectional and cannot stream without wasteful sliding-window recomputation.
   * FastConformer caches both **Attention K/V** (bounded left context) and **Causal Convolution states** across fixed audio chunks (e.g., 80 ms, 160 ms, 480 ms, 1120 ms). Every audio frame is computed **exactly once**.
2. **RNN-T Decoder (No Hallucination Loops):**
   * Unlike Whisper or Canary AED decoders, RNN-T cannot get stuck in repetition loops on silence or noisy telephony audio.
   * Unlike pure CTC, RNN-T includes a lightweight **Prediction Network** (autoregressive text state) that learns Bangla–English code-switching transitions and dialectal phrasing directly inside the streaming decoder.
3. **Strong Acoustic Transfer:**
   * Because the 600M encoder is already pretrained on **Hindi (`hi`)** and **English (`en`)** (plus 30+ languages), it already represents South Asian retroflex/aspirated consonants and English phonetics well.

---

## 2. Fine-Tuning Strategy (Adding Bangla + English + Dialects)

Because the pretrained tokenizer does not contain Bengali Unicode characters, fine-tuning follows a clean 4-step NeMo workflow:

### Step 1: Decide Your Dialect Transcription Target (and Downstream LLM Integration)
Sylheti, Noakhali, Barishal, and Chittagonian differ in **phonetics, morphology, and vocabulary** (not just accent). Because downstream LLMs / RAG agents only understand **Standard Bangla (*Cholito*) + English**, you must design for that explicitly—**without** breaking streaming ASR alignment:

* **Why NOT force Streaming RNN-T to output Standard Bangla directly:**
  * Streaming RNN-T / CTC relies on **monotonic alignment** between spoken syllables and written characters. Labeling Chittagonian (*"অঁনে কেন আছন?"*) or Sylheti (*"কিতা কররায়?"*) as Standard Bangla (*"আপনি কেমন আছেন?"* / *"কী করছো?"*) creates severe audio–text mismatch, hurts WER, and requires 5×–10× more labeled audio.
* **Recommended 3-Stage Production Architecture (Streaming ASR → Dialect Normalizer → Main LLM):**

```text
[Caller Audio: Sylheti / Noakhali / Barishal / Chittagonian + English]
        │
        ▼  (~100–200 ms, streaming)
1. Streaming FastConformer-RNNT (Verbatim Bengali + English script)
   e.g. "অঁনে আঁরে একখান credit card দিবা নি?"
        │
        ▼  (~30–80 ms on finalized turn)
2. Tiny Dialect Normalizer (Fine-tuned 1.5B–3B LLM, e.g., Qwen/Gemma via vLLM/llama.cpp)
   e.g. "আপনি আমাকে একটি credit card দেবেন কি?"
        │
        ▼
3. Main Reasoning / RAG / Voice-Agent LLM (Standard Bangla + English)
```

* **Why this 3-stage design wins in production:**
  1. **10× cheaper to train:** Dialect → Standard Bangla normalization is pure **text-to-text LoRA SFT** on a tiny 1.5B–3B model (~20k–50k text pairs, ~1 hour on a single GPU) with zero extra audio recording required.
  2. **Higher accuracy on heavy dialects:** A 1.5B–3B text LLM handles Chittagonian/Sylheti grammar & vocabulary shifts far better than a 600M streaming RNN-T decoder.
  3. **Free ASR cleanup:** The same normalizer fixes punctuation, currency/account number formatting, and minor ASR phonetic typos before the main LLM sees the text.
  4. **Auditability:** You keep both the **verbatim** transcript (for compliance/QA) and the **Standard Bangla** transcript (for downstream LLM/CRM workflows).

*(Note: Direct Audio → Standard Bangla in a single model is only practical for **offline** call analytics using an Audio-LLM like `nvidia/canary-qwen-2.5b`, where the decoder itself is an LLM.)*

### Step 2: Train a Joint Bangla + English Tokenizer
* Train a **SentencePiece BPE** tokenizer (**2,048 to 4,096 tokens**) on a balanced corpus of:
  * Standard Bengali text
  * Bangladeshi regional dialect transcripts
  * English text + common Bangla–English code-switched sentences
  * Digits and basic punctuation
* This lets a **single streaming model** emit both Bengali and Latin scripts seamlessly without language-ID switching.

### Step 3: Swap Vocabulary in NeMo
Use NeMo's built-in vocabulary swap:
```python
model.change_vocabulary(
    new_tokenizer_dir="/path/to/bn_en_bpe_tokenizer",
    new_tokenizer_type="bpe",
)
```
* **Keeps:** All pretrained 600M Cache-Aware FastConformer encoder weights.
* **Re-initializes:** Only the RNN-T Prediction Network embedding/output layers and Joint Network head for your new Bangla + English vocabulary.

### Step 4: Two-Stage Fine-Tuning
1. **Stage 1 — Decoder/Joint Warmup (1,000–2,000 steps):**
   * Freeze the FastConformer encoder (or use 10× lower LR) so the randomly initialized bilingual RNN-T head aligns cleanly without destabilizing the pretrained acoustic features.
2. **Stage 2 — Full Unfrozen Fine-Tune:**
   * Unfreeze all weights with `bf16` mixed precision and cosine LR schedule.
   * Enable **multi-lookahead cache-aware streaming** (`att_context_size`) so one checkpoint supports multiple latency profiles at inference time.
   * **Production Augmentations (Essential for Bangladesh Calls):**
     * SpecAugment (frequency & time masking)
     * Speed perturbation (`0.9x`, `1.0x`, `1.1x`)
     * Background noise / room reverb mixing
     * **8 kHz telephony codec downsampling/upsampling** for phone call robustness

---

## 3. Hardware, Storage & Software Requirements

### Compute & Time Estimates
| Tier | Dataset Size | GPU Requirement | Estimated Training Time |
|---|---|---|---|
| **Prototype / PoC** | 100–300 hours | **1× 24 GB GPU** (RTX 3090 / 4090 / L4 / A10G, `bf16` + grad accum) | ~12–36 hours |
| **Production (Dialects + Code-Switch)** | 1,000–3,000+ hours | **1× A100 80GB** or **4× A100/H100 (DDP)** | 2–4 days (1× A100) / < 1 day (4× A100) |

### System & Storage
* **System RAM:** 64 GB+ recommended.
* **Disk:** 1 TB+ fast NVMe SSD. Once your dataset exceeds ~500 hours, pack audio into **NeMo Tarred WebDataset** shards (or **Lhotse** cuts) to avoid random-read I/O bottlenecks.
* **Software Stack:** Linux, CUDA 12.x, PyTorch, `nemo_toolkit[asr]`, `sentencepiece`, `lhotse`, `ffmpeg`.

---

## 4. Open Datasets for Bangla–English & Bangladeshi Dialects

Combine datasets across three buckets so the model nails **code-switching**, **regional dialects**, and **pure English**:

### A. Bangla + English Code-Mixed Datasets
| Dataset | Platform | Notes |
|---|---|---|
| **`fayez94/code-mixed-bangla-english-asr`** | Hugging Face | Dedicated Bangla–English code-switched ASR audio + transcripts. |
| **`psdn-ai/bangla-10k`** | Hugging Face | Large read + conversational corpus from Bangladesh & India; conversational multi-speaker tracks naturally capture urban code-switching (e.g., *"credit card"*, *"EMI"*). |
| **`pr0mila-gh0sh/MediBeng`** | Hugging Face | Clinical/healthcare Bangla–English code-switched speech + transcripts. |

### B. Bangladeshi Regional Dialect Datasets (Sylhet, Noakhali, Barishal, etc.)
| Dataset | Platform | Notes |
|---|---|---|
| **Bengali.AI *Bhasha-Bichitra* (ভাষা-বিচিত্রা)** | Kaggle | Spontaneous speech across Bangladesh districts including **Sylhet, Noakhali, Barishal, Chittagong, Rangpur, Kishoreganj, Tangail, Habiganj, Sandwip**. |
| **RegSpeech12** | Academic / Open | Spontaneous regional Bengali speech covering 12 major Bangladeshi districts (including Sylhet, Noakhali, Barishal). |
| **Bengali.AI Speech Recognition (MaCro / OOD-Speech)** | Kaggle | ~1,200 hours of crowdsourced Bangladeshi out-of-distribution speech with diverse accents and recording environments. |

### C. Base Bangla & English Anchor Corpora
* **Bangla:** `OpenSLR-53` (Large Bengali ASR), `Shrutilipi`, `Mozilla Common Voice (bn)`.
* **English (15–25% of training mix):** `LibriSpeech` + `Common Voice (en)` so pure English phrases stay sharp.
* **Strict Evaluation Benchmark (Never train on this):** `google/fleurs` (`bn_in` + `en_us`) + your own held-out Bangladeshi call recordings (Dhaka code-switched + Sylheti + Noakhali + Barishal).

---

## 5. The Production Data Flywheel (Pseudo-Labeling)

Because labeled code-switched and regional dialect audio is limited, use **Teacher–Student Pseudo-Labeling** powered by the exact local stack already built in this repo:

```text
Unlabeled Bangladeshi Audio (Podcasts, YouTube vlogs, Regional interviews, Calls)
        │
        ▼
[1] NVIDIA Nemotron 3 Diarization (segments speech & removes silence/overlap)
        │
        ▼
[2] Indic-Transcribe-Flex + Strict Bangla/English Logit Mask (offline Teacher)
        │
        ▼
[3] Confidence Filtering + Light Human Spot-Check (Gold Eval + Clean Pseudo-Labels)
        │
        ▼
[4] Fine-Tune nvidia/nemotron-3.5-asr-streaming-0.6b (Fast Streaming Student)
        │
        ▼
[5] Export to ONNX / TensorRT → Sub-200ms Production Streaming Server
```

This lets you scale from ~300 hours of public labeled data to **2,000–5,000+ hours** of real-world Bangladeshi speech at minimal labeling cost.
