# 3. Modal A100-40GB Training Runbook (100.14 Hours Bangla + English + Regional Dialects)

Complete configuration, dataset recipe, and operational commands for the detached Modal A100-40GB fine-tuning run of **`nvidia/nemotron-3.5-asr-streaming-0.6b`** ([modal_train.py](../modal_train.py)).

---

## 1. Run Metadata
* **Modal App:** `bangla-asr-nemotron-3-5` (profile `shawon9324`)
* **Live Run Dashboard:** https://modal.com/apps/shawon9324/main/ap-iPMhnz97Rw3dq7JXVZ1H0t
* **Persistent Modal Volume:** `bangla-asr-vol` (mounted at `/vol`)
* **Base Model:** `nvidia/nemotron-3.5-asr-streaming-0.6b` (Cache-Aware Streaming FastConformer-RNNT, `OpenMDW-1.1` license)
* **Total Parameters:** `623 M` (`609 M` FastConformer encoder + `4.5 M` prompt kernel + `7.9 M` RNN-T decoder + `2.4 M` RNN-T joint)

---

## 2. Prepared Dataset (**100.14 Hours | 40,593 Clips**)

All audio clips are standardized to **`16,000 Hz` (16 kHz) mono `PCM_16` WAV** (`0.5s – 18.0s`), with Bengali Unicode **NFC** normalization, RegSpeech12 `<>` tags stripped, and **punctuation preserved** (`,`, `।`, `.`, `?`, `!`, `-`).

| Source Tag | Dataset | Hours | Notes |
|---|---|---|---|
| `regspeech12` | `mdrezuwanhassan/regspeech12` (Kaggle) | **55.00 hrs** | 12 Bangladeshi districts (Sylhet, Noakhali, Barishal, Chittagong, Rangpur, etc.), `<>` cleaned |
| `sknahin_cv` | `SKNahin/open-large-bengali-asr-data` (`commonvoice`) | **20.00 hrs** | Crowdsourced Bangladeshi Bangla with real punctuation |
| `fleurs_en` | `google/fleurs` (`en_us`) | **6.92 hrs** | Clean English anchor |
| `codemix_medibeng` | `pr0mila-gh0sh/MediBeng` | **5.69 hrs** | Bangla + English code-switching (punctuated) |
| `sknahin_gali` | `SKNahin/open-large-bengali-asr-data` (`gali`) | **5.00 hrs** | Informal / slang Bangladeshi Bangla |
| `openslr_bn` | `intelsense/openslr-bangla` | **4.32 hrs** | Pure Bangla (371 rows with any `[A-Za-z]` character dropped) |
| `codemix_fayez` | `fayez94/code-mixed-bangla-english-asr` | **3.21 hrs** | Natural Bangladeshi Bangla + English code-switching |
| **Total** | **7 Curated Sources** | **100.14 hrs** | **`39,531` train clips / `1,062` val clips** |

### Joint Bangla + English Tokenizer
* **Type:** SentencePiece BPE (`vocab_size = 2048`, `character_coverage = 1.0`, `normalization_rule_name = identity`, `split_digits = True`, `byte_fallback = False`)
* **Balancing:** Upsampled Bangla/Regional, Code-Mixed, and English buckets so neither script gets under-merged.
* **Prompt Mode:** Unified language-agnostic `auto_index` (`unified_auto_ratio = 1.0`, manifest `lang = "en"`, `language = "en"`).

---

## 3. A100-40GB Training Config

| Setting | Stage 1 (Warmup) | Stage 2 (Full Fine-Tune) |
|---|---|---|
| **GPU** | `A100-40GB` | `A100-40GB` |
| **Precision** | `bf16-mixed` | `bf16-mixed` |
| **Trainable Params** | `14.7 M` (encoder frozen) | **All `623 M`** (all 24 Conformer layers unfrozen) |
| **Batch Size** | `16` micro × `2` accum = **`32` effective** | `16` micro × `2` accum = **`32` effective** |
| **Epochs / Steps** | `1.5` epochs (`1,852` steps) | `15` epochs (`18,525` steps) |
| **Optimizer & LR** | `AdamW` (`lr=1e-3`, `wd=1e-3`) | `AdamW` (`lr=4e-4`, `wd=1e-3`) |
| **LR Scheduler** | `CosineAnnealing` (`min_lr=1e-5`, 10% warmup) | `CosineAnnealing` (`min_lr=1e-5`, 8% warmup) |
| **Loss Reduction** | `RNNTLoss` (`reduction="mean_batch"`) | `RNNTLoss` (`reduction="mean_batch"`) |
| **Hard Timeout** | Combined **`10 hours`** (`timeout=10 * 3600`, max ~\$21) | — |

---

## 4. Saved Outputs on Modal Volume (`bangla-asr-vol`)

Committed (`vol.commit()`) after **every validation epoch**:
```text
/vol/
├── data/
│   ├── wavs/                         # 40,593 resampled 16 kHz mono WAVs
│   ├── train_manifest.json           # 39,531 clips
│   ├── val_manifest.json             # 1,062 clips
│   ├── dataset_summary.json          # Exact hours breakdown
│   └── bn_en_bpe_tokenizer/          # tokenizer.model, tokenizer.vocab, vocab.txt
└── outputs/
    ├── metrics.jsonl                 # Per-epoch step, avg_train_loss, val_wer, elapsed_min
    ├── eval_predictions.txt          # Final WER/CER + REF vs PRED per dataset
    └── checkpoints/
        ├── stage1_warmup.nemo        # End of Stage 1 warmup
        ├── latest.nemo               # Always the most recent epoch (for resuming)
        ├── best.nemo                 # Lowest val_wer checkpoint (best for inference)
        └── final.nemo                # End of Stage 2
```

---

## 5. Operational Commands (Work From ANY PC)

```bash
# 1. View live metrics & final evaluation report from any machine
conda run -n ML modal run modal_train.py::show_results

# 2. Download your best trained streaming model
conda run -n ML modal volume get bangla-asr-vol /outputs/checkpoints/best.nemo ./nemotron_bn_en_best.nemo

# 3. Download the evaluation report
conda run -n ML modal volume get bangla-asr-vol /outputs/eval_predictions.txt ./eval_predictions.txt

# 4. Resume training later from latest.nemo (skips Stage 1 automatically)
conda run -n ML modal run --detach modal_train.py::train_a100 --resume

# 5. Stop a detached run early if needed
conda run -n ML modal app list
conda run -n ML modal app stop <app-id>
```

### Moving Checkpoints to Another Modal Account
1. Download `latest.nemo` (and optionally `data/` manifests/tokenizer) from Account A via `modal volume get`.
2. Authenticate Account B (`modal token new`), upload `latest.nemo` to `/outputs/checkpoints/latest.nemo` via `modal volume put bangla-asr-vol ./latest.nemo /outputs/checkpoints/latest.nemo`.
3. Run `modal run --detach modal_train.py::train_a100 --resume`.

---

## 6. Ideas for Next Iteration (v2)
* Add `EarlyStopping(monitor="val_wer", patience=3)` to stop early and save credits once `val_wer` plateaus.
* Test `batch_size=32, accumulate_grad_batches=1` on A100-40GB for ~15–20% higher throughput.
* Add **8 kHz telephony augmentation + background noise** for real phone-call robustness.
* Export `best.nemo` to **ONNX / TensorRT** for sub-200ms production streaming inference.
