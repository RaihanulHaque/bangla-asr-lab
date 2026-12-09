"""Modal cloud pipeline for fine-tuning nvidia/nemotron-3.5-asr-streaming-0.6b
on ~100+ hours of Bangladeshi Bangla + Regional Dialects + Bangla-English Code-Mixed + English.

Usage (from conda env ML):
    1. CPU-only data prep (~$0.15, detached — safe to close PC):
       modal run --detach modal_train.py::prep_data

    2. A100-40GB training (hard 9h cap <= ~$19, detached — watch live at https://modal.com/apps):
       modal run --detach modal_train.py::train_a100

    3. View metrics & sample predictions from ANY PC:
       modal run modal_train.py::show_results
"""

from __future__ import annotations

import modal

APP_NAME = "bangla-asr-nemotron-3-5"
VOL_NAME = "bangla-asr-vol"
VOL_MOUNT = "/vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

# Lightweight CPU image for data download, resampling, manifests, & BPE tokenizer
cpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install(
        "datasets>=3.0",
        "huggingface_hub",
        "kagglehub",
        "openpyxl",
        "pandas",
        "numpy",
        "scipy",
        "soundfile",
        "sentencepiece",
        "tqdm",
    )
)

# GPU image with full NVIDIA CUDA Toolkit (includes libnvvm.so for NeMo Numba RNN-T) + NeMo ASR
gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("ffmpeg", "libsndfile1", "sox", "git", "build-essential")
    .pip_install(
        "torch>=2.4",
        "torchaudio>=2.4",
        "nemo_toolkit[asr]",
        "numba-cuda",
        "sentencepiece",
        "soundfile",
        "scipy",
        "jiwer",
        "tqdm",
        "huggingface_hub",
    )
    .env({
        "CUDA_HOME": "/usr/local/cuda",
        "LD_LIBRARY_PATH": "/usr/local/cuda/lib64:/usr/local/cuda/nvvm/lib64",
        "NUMBA_CUDA_USE_NVIDIA_BINDING": "0",
    })
)

CFG = {
    "model_name": "nvidia/nemotron-3.5-asr-streaming-0.6b",
    "sample_rate": 16000,
    "min_duration": 0.5,
    "max_duration": 18.0,
    # Dataset hour caps (~100-115 hours total)
    "max_regspeech_hours": 55.0,
    "max_openslr_hours": 40.0,
    "max_fayez_cm_hours": 15.0,
    "max_medibeng_hours": 15.0,
    "max_en_hours": 10.0,
    # Joint Bangla + English BPE tokenizer
    "vocab_size": 2048,
    # A100-40GB training config (effective batch = 16 * 2 = 32)
    "batch_size": 16,
    "accumulate_grad_batches": 2,
    "num_workers": 4,
    "warmup_epochs": 1.5,
    "warmup_lr": 1e-3,
    "finetune_epochs": 15,
    "finetune_lr": 4e-4,
}


@app.function(
    image=cpu_image,
    cpu=4,
    memory=16384,
    timeout=3 * 3600,
    volumes={VOL_MOUNT: vol},
)
def prep_data() -> None:
    """Download all 5 datasets on cheap CPU, clean Bengali NFC + strip <>, build manifests & BPE tokenizer."""
    import io
    import json
    import math
    import random
    import re
    import subprocess
    import unicodedata
    from collections import defaultdict
    from pathlib import Path

    import kagglehub
    import numpy as np
    import pandas as pd
    import sentencepiece as spm
    import soundfile as sf
    from datasets import Audio, load_dataset
    from scipy.signal import resample_poly

    data_dir = Path(VOL_MOUNT) / "data"
    wav_dir = data_dir / "wavs"
    tok_dir = data_dir / "bn_en_bpe_tokenizer"
    for d in (data_dir, wav_dir, tok_dir):
        d.mkdir(parents=True, exist_ok=True)

    sr_target = CFG["sample_rate"]
    min_dur = CFG["min_duration"]
    max_dur = CFG["max_duration"]

    def normalize_text(text: str) -> str:
        if not isinstance(text, str):
            return ""
        text = text.replace("<>", " ")
        text = unicodedata.normalize("NFC", text.strip())
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def decode_raw_audio_bytes(raw_bytes: bytes) -> tuple[np.ndarray | None, int | None]:
        """Decode raw WAV/FLAC/OGG/MP3/M4A bytes with soundfile, falling back to ffmpeg (zero torchcodec!)."""
        try:
            arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
            return arr.mean(axis=1), int(sr)
        except Exception:
            proc = subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                    "-i", "pipe:0", "-ac", "1", "-ar", str(sr_target), "-f", "f32le", "pipe:1",
                ],
                input=raw_bytes,
                capture_output=True,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                return np.frombuffer(proc.stdout, dtype=np.float32).copy(), sr_target
            return None, None

    def extract_audio_array(audio_obj):
        if not isinstance(audio_obj, dict):
            return None, None
        raw = audio_obj.get("bytes")
        if raw:
            return decode_raw_audio_bytes(raw)
        path = audio_obj.get("path")
        if path and Path(path).is_file():
            return decode_raw_audio_bytes(Path(path).read_bytes())
        return None, None

    def save_16k(arr: np.ndarray, sr: int, out_path: Path) -> float:
        if sr != sr_target:
            g = math.gcd(sr, sr_target)
            arr = resample_poly(arr, sr_target // g, sr // g).astype(np.float32)
        dur = len(arr) / float(sr_target)
        if min_dur <= dur <= max_dur:
            sf.write(str(out_path), arr, sr_target, subtype="PCM_16")
            return round(dur, 3)
        return 0.0

    all_records: list[dict] = []

    # 1. RegSpeech12 — reuse existing 55h cached on Volume if already prepared!
    existing_reg = []
    for mf in (data_dir / "train_manifest.json", data_dir / "val_manifest.json"):
        if mf.exists():
            for line in mf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("source") == "regspeech12" and Path(rec["audio_filepath"]).is_file():
                    existing_reg.append(rec)

    if len(existing_reg) > 1000:
        reg_hrs = sum(r["duration"] for r in existing_reg) / 3600.0
        print(f"\n=== [1/5] Reusing cached RegSpeech12 from Volume: {len(existing_reg)} clips ({reg_hrs:.2f} hrs) ===")
        all_records.extend(existing_reg)
    else:
        print("\n=== [1/5] Downloading RegSpeech12 via kagglehub ===")
        try:
            reg_root = Path(kagglehub.dataset_download("mdrezuwanhassan/regspeech12"))
            print("RegSpeech12 downloaded to:", reg_root)
            audio_by_name, audio_by_stem = {}, {}
            for f in reg_root.rglob("*.wav"):
                audio_by_name[f.name] = f
                audio_by_stem[f.stem] = f
            print(f"Indexed {len(audio_by_name)} .wav files in RegSpeech12.")

            xlsx_files = sorted(reg_root.rglob("*.xlsx"))
            train_xlsx = next((f for f in xlsx_files if "train" in f.name.lower()), xlsx_files[0])
            df = pd.read_excel(train_xlsx)
            print(f"Loaded {train_xlsx.name} | rows={len(df)} | cols={list(df.columns)}")

            path_cands = ["file_name", "filename", "audio_path", "file_path", "filepath", "path", "audio", "id", "file_id", "wav"]
            text_cands = ["transcripts", "transcript", "text", "sentence", "transcription", "annotated_text", "utterance", "label", "bangla", "regional"]
            cols_lower = {str(c).lower().strip(): c for c in df.columns}
            path_col = next((cols_lower[c] for c in path_cands if c in cols_lower), None)
            text_col = next((cols_lower[c] for c in text_cands if c in cols_lower), None)
            if path_col is None:
                for c in df.columns:
                    vals = df[c].dropna().astype(str).head(20)
                    if any(Path(v).name in audio_by_name or Path(v).stem in audio_by_stem for v in vals):
                        path_col = c
                        break
            if text_col is None:
                str_cols = [c for c in df.columns if c != path_col and not pd.api.types.is_numeric_dtype(df[c])]
                text_col = max(str_cols, key=lambda c: df[c].dropna().astype(str).str.len().mean())

            print(f"RegSpeech12 columns: path_col={path_col!r}, text_col={text_col!r}")
            df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
            reg_hours, reg_count = 0.0, 0
            for _, row in df.iterrows():
                if reg_hours >= CFG["max_regspeech_hours"]:
                    break
                raw_path = str(row[path_col]).strip()
                text = normalize_text(str(row[text_col]))
                if not text or text.lower() == "nan":
                    continue
                p = Path(raw_path)
                src_audio = (
                    (reg_root / raw_path)
                    if (reg_root / raw_path).is_file()
                    else audio_by_name.get(p.name) or audio_by_stem.get(p.stem)
                )
                if src_audio is None:
                    continue
                try:
                    wav, sr = sf.read(str(src_audio), dtype="float32", always_2d=True)
                    wav = wav.mean(axis=1)
                    out_wav = wav_dir / f"reg_{reg_count:06d}.wav"
                    dur = save_16k(wav, sr, out_wav)
                    if dur > 0:
                        all_records.append(
                            {"audio_filepath": str(out_wav), "duration": dur, "text": text, "source": "regspeech12"}
                        )
                        reg_hours += dur / 3600.0
                        reg_count += 1
                        if reg_count % 2000 == 0:
                            print(f"  RegSpeech12 progress: {reg_count} clips ({reg_hours:.2f} hrs)")
                except Exception:
                    continue
            print(f"Loaded RegSpeech12: {reg_count} clips ({reg_hours:.2f} hrs)")
        except Exception as exc:
            print(f"WARNING: RegSpeech12 failed: {exc}")

    # Helper for Hugging Face streaming datasets
    def ingest_hf(
        ds_name: str,
        config_name: str | None,
        split: str,
        tag: str,
        max_hrs: float,
        text_keys: tuple[str, ...],
        drop_if_english: bool = False,
    ):
        print(f"\n=== Streaming {ds_name} ({config_name or 'default'} / {split}) [cap {max_hrs}h] ===")
        try:
            kwargs = {"split": split, "streaming": True}
            ds = load_dataset(ds_name, config_name, **kwargs) if config_name else load_dataset(ds_name, **kwargs)
            ds = ds.cast_column("audio", Audio(decode=False))
            hrs, cnt = 0.0, 0
            for item in ds:
                if hrs >= max_hrs:
                    break
                text = ""
                for k in text_keys:
                    if k in item and item[k]:
                        text = normalize_text(str(item[k]))
                        break
                if not text:
                    continue
                if drop_if_english and re.search(r"[A-Za-z]", text):
                    continue
                try:
                    arr, sr = extract_audio_array(item.get("audio"))
                    if arr is None or arr.size == 0:
                        continue
                    out_wav = wav_dir / f"{tag}_{cnt:06d}.wav"
                    dur = save_16k(arr, sr, out_wav)
                    if dur > 0:
                        all_records.append(
                            {"audio_filepath": str(out_wav), "duration": dur, "text": text, "source": tag}
                        )
                        hrs += dur / 3600.0
                        cnt += 1
                        if cnt % 2000 == 0:
                            print(f"  {tag} progress: {cnt} clips ({hrs:.2f} hrs)")
                except Exception:
                    continue
            print(f"Loaded {tag}: {cnt} clips ({hrs:.2f} hrs)")
        except Exception as exc:
            print(f"WARNING: {ds_name} failed: {exc}")

    # 2. Bangladeshi OpenSLR-53 (drop any row containing even 1 English letter)
    ingest_hf(
        "intelsense/openslr-bangla",
        None,
        "train",
        "openslr_bn",
        CFG["max_openslr_hours"],
        ("text", "sentence", "transcription"),
        drop_if_english=True,
    )
    # 3. Bangladeshi Bangla + English code-mixed
    ingest_hf("fayez94/code-mixed-bangla-english-asr", None, "train", "codemix_fayez", CFG["max_fayez_cm_hours"], ("transcription", "text"))
    # 4. MediBeng Bangla + English code-mixed
    ingest_hf("pr0mila-gh0sh/MediBeng", None, "train", "codemix_medibeng", CFG["max_medibeng_hours"], ("text", "transcription"))
    # 5. Clean English anchor
    ingest_hf("google/fleurs", "en_us", "train", "fleurs_en", CFG["max_en_hours"], ("raw_transcription", "transcription", "text"))

    total_hrs = sum(r["duration"] for r in all_records) / 3600.0
    print(f"\n=== TOTAL COMBINED DATASET: {len(all_records)} clips ({total_hrs:.2f} hours) ===")
    assert len(all_records) > 100, "Dataset preparation yielded too few clips!"

    # Stratified 96% train / 4% val split
    random.seed(42)
    by_src = defaultdict(list)
    for r in all_records:
        by_src[r["source"]].append(r)

    train_records, val_records = [], []
    for src, items in by_src.items():
        random.shuffle(items)
        n_val = min(300, max(25, int(0.04 * len(items))))
        val_records.extend(items[:n_val])
        train_records.extend(items[n_val:])
        print(f"  {src:18s}: train={len(items)-n_val:6d} | val={n_val:4d}")

    random.shuffle(train_records)
    random.shuffle(val_records)

    def write_manifest(path: Path, recs: list[dict]):
        with path.open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(
                    json.dumps(
                        {
                            "audio_filepath": r["audio_filepath"],
                            "duration": r["duration"],
                            "text": r["text"],
                            "source": r["source"],
                            "lang": "en",
                            "language": "en",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    write_manifest(data_dir / "train_manifest.json", train_records)
    write_manifest(data_dir / "val_manifest.json", val_records)

    # Train balanced joint Bangla + English BPE tokenizer (2,048 tokens)
    print(f"\n=== Training {CFG['vocab_size']}-token Joint Bangla + English BPE Tokenizer ===")
    bn_lines = [r["text"] for r in train_records if r["source"] in ("regspeech12", "openslr_bn")]
    cm_lines = [r["text"] for r in train_records if r["source"] in ("codemix_fayez", "codemix_medibeng")]
    en_lines = [r["text"] for r in train_records if r["source"] == "fleurs_en"]

    target_n = max(len(bn_lines), 1000)

    def upsample(lines, n):
        if not lines:
            return []
        return (lines * ((n // len(lines)) + 1))[:n]

    corpus_lines = upsample(bn_lines, target_n) + upsample(cm_lines, target_n) + upsample(en_lines, int(target_n * 0.8))
    corpus_file = data_dir / "bpe_corpus.txt"
    corpus_file.write_text("\n".join(corpus_lines), encoding="utf-8")

    spm.SentencePieceTrainer.train(
        input=str(corpus_file),
        model_prefix=str(tok_dir / "tokenizer"),
        model_type="bpe",
        vocab_size=CFG["vocab_size"],
        character_coverage=1.0,
        normalization_rule_name="identity",
        split_digits=True,
        remove_extra_whitespaces=True,
        byte_fallback=False,
    )
    sp = spm.SentencePieceProcessor(model_file=str(tok_dir / "tokenizer.model"))
    (tok_dir / "vocab.txt").write_text(
        "\n".join(sp.id_to_piece(i) for i in range(sp.get_piece_size())) + "\n", encoding="utf-8"
    )
    print(f"Tokenizer ready ({sp.get_piece_size()} tokens). Sample tokenizations:")
    for s in [
        "আজকে office-এ একটা urgent meeting আছে।",
        "অঁনে আঁরে একখান credit card দিবা নি?",
        "কিতা কররায় ভাই, server কি down?",
    ]:
        print(" ", s, "->", sp.encode(s, out_type=str))

    summary = {
        "total_clips": len(all_records),
        "total_hours": round(total_hrs, 2),
        "train_clips": len(train_records),
        "val_clips": len(val_records),
        "by_source_hours": {
            src: round(sum(x["duration"] for x in items) / 3600.0, 2) for src, items in by_src.items()
        },
        "vocab_size": sp.get_piece_size(),
    }
    (data_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    vol.commit()
    print("\nData prep committed to Modal Volume! Summary:\n", json.dumps(summary, indent=2))


@app.function(
    image=cpu_image,
    cpu=4,
    memory=16384,
    timeout=7200,
    volumes={VOL_MOUNT: vol},
)
def pack_wavs() -> None:
    """Pack 40k WAVs into resume-safe 10k-file shards (/vol/data/wavs_0.tar ... wavs_4.tar) for fast NVMe staging."""
    import io
    import shutil
    import tarfile
    import time
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    vol.reload()
    t0 = time.time()
    data_dir = Path(VOL_MOUNT) / "data"
    wav_dir = data_dir / "wavs"
    files = sorted(wav_dir.glob("*.wav"))
    shard_size = 10000
    n_shards = (len(files) + shard_size - 1) // shard_size
    print(f"Sharded packing {len(files)} WAVs into {n_shards} shards (resume-safe)...", flush=True)

    def read_one(p: Path) -> tuple[str, bytes]:
        return f"wavs/{p.name}", p.read_bytes()

    for s in range(n_shards):
        dst_tar = data_dir / f"wavs_{s}.tar"
        if dst_tar.exists() and dst_tar.stat().st_size > 100_000_000:
            print(f"  [Shard {s+1}/{n_shards}] Already committed ({dst_tar.stat().st_size/1024**3:.2f} GB) — skipping!", flush=True)
            continue
        shard_files = files[s * shard_size : (s + 1) * shard_size]
        tmp_tar = Path(f"/tmp/wavs_{s}.tar")
        ts = time.time()
        with tarfile.open(tmp_tar, "w") as tf, ThreadPoolExecutor(max_workers=8) as ex:
            done = 0
            for start in range(0, len(shard_files), 16):
                for arcname, data in ex.map(read_one, shard_files[start : start + 16]):
                    info = tarfile.TarInfo(name=arcname)
                    info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))
                    done += 1
                    if done % 2000 == 0 or done == len(shard_files):
                        gb = tmp_tar.stat().st_size / (1024**3)
                        print(f"  [Shard {s+1}/{n_shards}] {done}/{len(shard_files)} ({gb:.2f} GB) in {time.time()-ts:.1f}s", flush=True)
        shutil.copyfile(tmp_tar, dst_tar)
        tmp_tar.unlink(missing_ok=True)
        vol.commit()
        print(f"  [Shard {s+1}/{n_shards}] Committed {dst_tar.name} ({dst_tar.stat().st_size/1024**3:.2f} GB)!", flush=True)

    print(f"All {n_shards} shards packed & committed in {(time.time()-t0)/60:.1f}m total!", flush=True)


@app.function(
    image=gpu_image,
    gpu="A100-40GB",
    cpu=4,
    memory=24576,
    timeout=9 * 3600,  # Hard 9h cap (~$23.14 max at $2.57/hr) to protect your Modal balance
    volumes={VOL_MOUNT: vol},
)
def train_a100(resume: bool = False) -> None:
    """Fine-tune all 623M params of nvidia/nemotron-3.5-asr-streaming-0.6b on A100-40GB using local NVMe."""
    import json
    import shutil
    import subprocess
    import time
    from pathlib import Path

    import lightning.pytorch as pl
    import nemo.collections.asr as nemo_asr
    import torch
    from jiwer import cer, wer
    from lightning.pytorch.callbacks import Callback
    from omegaconf import open_dict

    vol.reload()
    data_dir = Path(VOL_MOUNT) / "data"
    tok_dir = data_dir / "bn_en_bpe_tokenizer"
    out_dir = Path(VOL_MOUNT) / "outputs"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = out_dir / "metrics.jsonl"

    # --- STAGE AUDIO TO FAST LOCAL NVMe (/tmp/data) SO A100 NEVER WAITS ON NETWORK VOLUME ---
    local_data = Path("/tmp/data")
    local_data.mkdir(parents=True, exist_ok=True)
    shard_tars = sorted(data_dir.glob("wavs_*.tar"))
    single_tar = data_dir / "wavs.tar"
    tars_to_extract = shard_tars if shard_tars else ([single_tar] if single_tar.exists() else [])
    if tars_to_extract:
        t_stage = time.time()
        print(f"Extracting {len(tars_to_extract)} tar archive(s) to local NVMe /tmp/data/wavs ...", flush=True)
        for tp in tars_to_extract:
            subprocess.run(["tar", "-xf", str(tp), "-C", str(local_data)], check=True)
        print(f"NVMe staging complete in {time.time() - t_stage:.1f}s!", flush=True)
        use_local = True
    else:
        print("WARNING: No wavs tar archives found; falling back to /vol/data/wavs.", flush=True)
        use_local = False

    def stage_manifest(src_manifest: Path, dst_manifest: Path) -> list[dict]:
        recs = []
        with dst_manifest.open("w", encoding="utf-8") as fout:
            for line in src_manifest.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if use_local:
                    r["audio_filepath"] = r["audio_filepath"].replace("/vol/data/wavs", "/tmp/data/wavs")
                recs.append(r)
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
        return recs

    train_manifest = local_data / "train_manifest.json"
    val_manifest = local_data / "val_manifest.json"
    train_records = stage_manifest(data_dir / "train_manifest.json", train_manifest)
    val_records = stage_manifest(data_dir / "val_manifest.json", val_manifest)

    local_tok_dir = local_data / "bn_en_bpe_tokenizer"
    if local_tok_dir.exists():
        shutil.rmtree(local_tok_dir)
    shutil.copytree(tok_dir, local_tok_dir)

    print(
        f"GPU: {torch.cuda.get_device_name(0)} | train={len(train_records)} clips | val={len(val_records)} clips",
        flush=True,
    )

    latest_nemo = ckpt_dir / "latest.nemo"
    if resume and latest_nemo.exists():
        print("Resuming from:", latest_nemo, flush=True)
        asr_model = nemo_asr.models.ASRModel.restore_from(str(latest_nemo))
    else:
        print("Loading pretrained:", CFG["model_name"], flush=True)
        asr_model = nemo_asr.models.ASRModel.from_pretrained(CFG["model_name"])
        asr_model.change_vocabulary(new_tokenizer_dir=str(local_tok_dir), new_tokenizer_type="bpe")

    # Configure dataloaders (pretokenize=False for instant startup + local NVMe speed!)
    with open_dict(asr_model.cfg):
        if "input_cfg" in asr_model.cfg.train_ds:
            asr_model.cfg.train_ds.input_cfg = None
        asr_model.cfg.train_ds.manifest_filepath = str(train_manifest)
        asr_model.cfg.train_ds.batch_size = CFG["batch_size"]
        asr_model.cfg.train_ds.num_workers = CFG["num_workers"]
        asr_model.cfg.train_ds.use_bucketing = False
        asr_model.cfg.train_ds.pretokenize = False
        asr_model.cfg.train_ds.is_tarred = False
        asr_model.cfg.train_ds.pin_memory = True

        if "input_cfg" in asr_model.cfg.validation_ds:
            asr_model.cfg.validation_ds.input_cfg = None
        asr_model.cfg.validation_ds.manifest_filepath = str(val_manifest)
        asr_model.cfg.validation_ds.batch_size = CFG["batch_size"]
        asr_model.cfg.validation_ds.num_workers = CFG["num_workers"]
        asr_model.cfg.validation_ds.pretokenize = False
        asr_model.cfg.validation_ds.pin_memory = True

    asr_model.setup_training_data(asr_model.cfg.train_ds)
    asr_model.setup_validation_data(asr_model.cfg.validation_ds)
    for dl in (asr_model._train_dl, asr_model._validation_dl):
        if hasattr(dl, "dataset") and hasattr(dl.dataset, "unified_auto_ratio"):
            dl.dataset.unified_auto_ratio = 1.0

    asr_model.wer.log_prediction = False
    if hasattr(asr_model.loss, "reduction"):
        asr_model.loss.reduction = "mean_batch"
    if hasattr(asr_model.loss, "_loss") and hasattr(asr_model.loss._loss, "reduction"):
        asr_model.loss._loss.reduction = "mean_batch"

    eff_bs = CFG["batch_size"] * CFG["accumulate_grad_batches"]
    steps_per_epoch = max(1, len(train_records) // eff_bs)
    val_every_micro = max(50, steps_per_epoch * CFG["accumulate_grad_batches"])
    print(f"Effective batch={eff_bs} | ~{steps_per_epoch} steps/epoch")

    class ModalMetricsCallback(Callback):
        def __init__(self, stage_name: str, max_steps: int):
            self.stage = stage_name
            self.max_steps = max_steps
            self.losses: list[float] = []
            self.window_losses: list[float] = []
            self.last_logged_step = 0
            self.best_wer = 999.0
            self.t0 = time.time()
            self.t_last = time.time()

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            val = outputs["loss"] if isinstance(outputs, dict) and "loss" in outputs else outputs
            if hasattr(val, "detach"):
                v = float(val.detach().cpu())
                self.losses.append(v)
                self.window_losses.append(v)
            step = int(trainer.global_step)
            if step > 0 and step >= self.last_logged_step + 50:
                dt = max(time.time() - self.t_last, 1e-6)
                sps = (step - self.last_logged_step) / dt
                wavg = sum(self.window_losses) / max(len(self.window_losses), 1)
                self.window_losses.clear()
                self.last_logged_step = step
                self.t_last = time.time()
                print(
                    f"  [{self.stage} | Step {step:5d}/{self.max_steps}] "
                    f"loss={wavg:.2f} | {sps:.2f} steps/s | elapsed={(time.time()-self.t0)/60:.1f}m",
                    flush=True,
                )

        def on_validation_epoch_end(self, trainer, pl_module):
            if trainer.sanity_checking:
                return
            avg_loss = sum(self.losses) / len(self.losses) if self.losses else None
            self.losses.clear()
            m = trainer.callback_metrics
            vw = float(m["val_wer"].item()) if "val_wer" in m else None
            elapsed_min = round((time.time() - self.t0) / 60.0, 1)
            rec = {
                "stage": self.stage,
                "step": int(trainer.global_step),
                "max_steps": self.max_steps,
                "avg_train_loss": round(avg_loss, 3) if avg_loss is not None else None,
                "val_wer": round(vw * 100, 2) if vw is not None else None,
                "elapsed_min": elapsed_min,
            }
            with metrics_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"\n=== [{self.stage} | Step {rec['step']:5d}/{self.max_steps} | {elapsed_min}m] "
                f"avg_loss={rec['avg_train_loss']} | val_wer={rec['val_wer']}% ===",
                flush=True,
            )
            pl_module.save_to(str(ckpt_dir / "latest.nemo"))
            if vw is not None and vw < self.best_wer:
                self.best_wer = vw
                pl_module.save_to(str(ckpt_dir / "best.nemo"))
                print(f"  -> New best val_wer={vw*100:.2f}% saved to best.nemo!", flush=True)
            vol.commit()

    # --- STAGE 1: Frozen Encoder Warmup (skip if resuming) ---
    if not (resume and latest_nemo.exists()):
        s1_steps = max(100, int(steps_per_epoch * CFG["warmup_epochs"]))
        print(f"\n=== STAGE 1: Frozen Encoder Warmup ({s1_steps} steps, lr={CFG['warmup_lr']}) ===")
        asr_model.train()
        asr_model.encoder.freeze()
        with open_dict(asr_model.cfg):
            asr_model.cfg.optim.name = "adamw"
            asr_model.cfg.optim.lr = CFG["warmup_lr"]
            asr_model.cfg.optim.weight_decay = 1e-3
            asr_model.cfg.optim.sched = {
                "name": "CosineAnnealing",
                "warmup_steps": max(20, int(0.1 * s1_steps)),
                "min_lr": 1e-5,
                "max_steps": s1_steps,
            }

        t1 = pl.Trainer(
            accelerator="gpu",
            devices=1,
            max_steps=s1_steps,
            precision="bf16-mixed",
            accumulate_grad_batches=CFG["accumulate_grad_batches"],
            gradient_clip_val=1.0,
            log_every_n_steps=25,
            val_check_interval=val_every_micro,
            num_sanity_val_steps=0,
            callbacks=[ModalMetricsCallback("Stage1", s1_steps)],
            enable_checkpointing=False,
            logger=False,
        )
        t1.fit(asr_model)
        asr_model.save_to(str(ckpt_dir / "stage1_warmup.nemo"))
        vol.commit()

    # --- STAGE 2: Full Unfrozen A100 Fine-Tuning (All 625M params!) ---
    s2_steps = max(500, int(steps_per_epoch * CFG["finetune_epochs"]))
    print(f"\n=== STAGE 2: Full Unfrozen 625M Fine-Tuning ({s2_steps} steps, lr={CFG['finetune_lr']}) ===")
    asr_model.encoder.unfreeze()
    asr_model.train()

    with open_dict(asr_model.cfg):
        asr_model.cfg.optim.name = "adamw"
        asr_model.cfg.optim.lr = CFG["finetune_lr"]
        asr_model.cfg.optim.weight_decay = 1e-3
        asr_model.cfg.optim.sched = {
            "name": "CosineAnnealing",
            "warmup_steps": max(50, int(0.08 * s2_steps)),
            "min_lr": 1e-5,
            "max_steps": s2_steps,
        }

    t2 = pl.Trainer(
        accelerator="gpu",
        devices=1,
        max_steps=s2_steps,
        precision="bf16-mixed",
        accumulate_grad_batches=CFG["accumulate_grad_batches"],
        gradient_clip_val=1.0,
        log_every_n_steps=25,
        val_check_interval=val_every_micro,
        num_sanity_val_steps=0,
        callbacks=[ModalMetricsCallback("Stage2", s2_steps)],
        enable_checkpointing=False,
        logger=False,
    )
    t2.fit(asr_model)
    asr_model.save_to(str(ckpt_dir / "final.nemo"))

    # --- FINAL EVALUATION ACROSS ALL 5 DATASETS ---
    print("\n=== Running Final Evaluation on Validation Split ===")
    best_path = ckpt_dir / "best.nemo"
    eval_model = nemo_asr.models.ASRModel.restore_from(str(best_path if best_path.exists() else ckpt_dir / "final.nemo"))
    eval_model.eval()

    lines_out = ["=== FINAL EVALUATION REPORT ===\n"]
    by_src: dict[str, list[dict]] = {}
    for r in val_records:
        by_src.setdefault(r["source"], []).append(r)

    for src, recs in sorted(by_src.items()):
        subset = recs[:100]
        paths = [r["audio_filepath"] for r in subset]
        refs = [r["text"] for r in subset]
        hyps = eval_model.transcribe(paths, batch_size=16)
        preds = [h.text if hasattr(h, "text") else str(h) for h in hyps]
        w = wer(refs, preds) * 100
        c = cer(refs, preds) * 100
        header = f"[{src}] n={len(subset)} | WER={w:.2f}% | CER={c:.2f}%"
        print(header)
        lines_out.append("\n" + header + "\n" + "-" * len(header) + "\n")
        for r, p in zip(subset[:8], preds[:8]):
            lines_out.append(f"  REF : {r['text']}\n  PRED: {p}\n\n")

    (out_dir / "eval_predictions.txt").write_text("".join(lines_out), encoding="utf-8")
    vol.commit()
    print("\nAll checkpoints and eval_predictions.txt committed to Modal Volume:", VOL_NAME)


@app.function(image=cpu_image, volumes={VOL_MOUNT: vol})
def clean_openslr() -> None:
    """Drop any openslr_bn row containing even a single English letter (A-Z/a-z) and rebuild BPE tokenizer."""
    import json
    import re
    from collections import defaultdict
    from pathlib import Path
    import sentencepiece as spm

    vol.reload()
    data_dir = Path(VOL_MOUNT) / "data"
    tok_dir = data_dir / "bn_en_bpe_tokenizer"
    has_en = re.compile(r"[A-Za-z]")

    dropped, kept_openslr = 0, 0
    cleaned_splits: dict[str, list[dict]] = {}
    for split_name in ("train_manifest.json", "val_manifest.json"):
        p = data_dir / split_name
        out = []
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("source") == "openslr_bn":
                if has_en.search(rec.get("text", "")):
                    dropped += 1
                    continue
                kept_openslr += 1
            out.append(rec)
        p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
        cleaned_splits[split_name] = out

    train_records = cleaned_splits["train_manifest.json"]
    val_records = cleaned_splits["val_manifest.json"]
    all_records = train_records + val_records

    # Rebuild balanced 2,048-token BPE tokenizer on cleaned train split
    bn_lines = [r["text"] for r in train_records if r["source"] in ("regspeech12", "openslr_bn")]
    cm_lines = [r["text"] for r in train_records if r["source"] in ("codemix_fayez", "codemix_medibeng")]
    en_lines = [r["text"] for r in train_records if r["source"] == "fleurs_en"]
    target_n = max(len(bn_lines), 1000)

    def upsample(lines, n):
        return (lines * ((n // len(lines)) + 1))[:n] if lines else []

    corpus_lines = upsample(bn_lines, target_n) + upsample(cm_lines, target_n) + upsample(en_lines, int(target_n * 0.8))
    corpus_file = data_dir / "bpe_corpus.txt"
    corpus_file.write_text("\n".join(corpus_lines), encoding="utf-8")

    spm.SentencePieceTrainer.train(
        input=str(corpus_file),
        model_prefix=str(tok_dir / "tokenizer"),
        model_type="bpe",
        vocab_size=CFG["vocab_size"],
        character_coverage=1.0,
        normalization_rule_name="identity",
        split_digits=True,
        remove_extra_whitespaces=True,
        byte_fallback=False,
    )
    sp = spm.SentencePieceProcessor(model_file=str(tok_dir / "tokenizer.model"))
    (tok_dir / "vocab.txt").write_text(
        "\n".join(sp.id_to_piece(i) for i in range(sp.get_piece_size())) + "\n", encoding="utf-8"
    )

    by_src = defaultdict(list)
    for r in all_records:
        by_src[r["source"]].append(r)

    summary = {
        "openslr_dropped_with_english": dropped,
        "openslr_kept_pure_bangla": kept_openslr,
        "total_clips": len(all_records),
        "total_hours": round(sum(r["duration"] for r in all_records) / 3600.0, 2),
        "train_clips": len(train_records),
        "val_clips": len(val_records),
        "by_source_hours": {
            src: round(sum(x["duration"] for x in items) / 3600.0, 2) for src, items in by_src.items()
        },
        "vocab_size": sp.get_piece_size(),
    }
    (data_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    vol.commit()
    print("Cleaned openslr_bn & rebuilt tokenizer! Summary:\n", json.dumps(summary, indent=2))


@app.function(
    image=cpu_image,
    cpu=4,
    memory=16384,
    timeout=2 * 3600,
    volumes={VOL_MOUNT: vol},
)
def add_sknahin(cv_hours: float = 20.0, gali_hours: float = 5.0) -> None:
    """Append +20h commonvoice and +5h gali from SKNahin/open-large-bengali-asr-data (all resampled to 16 kHz mono)."""
    import io
    import json
    import math
    import random
    import re
    import subprocess
    import unicodedata
    from collections import defaultdict
    from pathlib import Path

    import numpy as np
    import sentencepiece as spm
    import soundfile as sf
    from datasets import Audio, load_dataset
    from scipy.signal import resample_poly

    vol.reload()
    data_dir = Path(VOL_MOUNT) / "data"
    wav_dir = data_dir / "wavs"
    tok_dir = data_dir / "bn_en_bpe_tokenizer"
    sr_target = CFG["sample_rate"]
    min_dur, max_dur = CFG["min_duration"], CFG["max_duration"]

    def normalize_text(text: str) -> str:
        if not isinstance(text, str):
            return ""
        text = text.replace("<>", " ")
        text = unicodedata.normalize("NFC", text.strip())
        return re.sub(r"\s+", " ", text).strip()

    def decode_raw_bytes(raw_bytes: bytes):
        try:
            arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
            return arr.mean(axis=1), int(sr)
        except Exception:
            proc = subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                    "-i", "pipe:0", "-ac", "1", "-ar", str(sr_target), "-f", "f32le", "pipe:1",
                ],
                input=raw_bytes,
                capture_output=True,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                return np.frombuffer(proc.stdout, dtype=np.float32).copy(), sr_target
            return None, None

    def save_16k(arr: np.ndarray, sr: int, out_path: Path) -> float:
        if sr != sr_target:
            g = math.gcd(sr, sr_target)
            arr = resample_poly(arr, sr_target // g, sr // g).astype(np.float32)
        dur = len(arr) / float(sr_target)
        if min_dur <= dur <= max_dur:
            sf.write(str(out_path), arr, sr_target, subtype="PCM_16")
            return round(dur, 3)
        return 0.0

    # Keep all previously prepared clean records (excluding any old sknahin runs)
    all_records: list[dict] = []
    for mf in (data_dir / "train_manifest.json", data_dir / "val_manifest.json"):
        if mf.exists():
            for line in mf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("source") not in ("sknahin_cv", "sknahin_gali"):
                    all_records.append(rec)
    print(f"Kept {len(all_records)} existing records ({sum(r['duration'] for r in all_records)/3600:.2f} hrs).")

    def stream_sknahin(split_name: str, tag: str, max_hrs: float):
        print(f"\n=== Streaming SKNahin/open-large-bengali-asr-data ({split_name}) [cap {max_hrs}h] ===")
        try:
            ds = load_dataset("SKNahin/open-large-bengali-asr-data", split=split_name, streaming=True)
            ds = ds.cast_column("audio", Audio(decode=False))
            hrs, cnt = 0.0, 0
            text_keys = ("sentence", "text", "transcription", "transcript", "label")
            for item in ds:
                if hrs >= max_hrs:
                    break
                text = ""
                for k in text_keys:
                    if k in item and item[k]:
                        text = normalize_text(str(item[k]))
                        break
                if not text:
                    continue
                audio_obj = item.get("audio")
                if not isinstance(audio_obj, dict):
                    continue
                raw = audio_obj.get("bytes")
                if not raw and audio_obj.get("path") and Path(audio_obj["path"]).is_file():
                    raw = Path(audio_obj["path"]).read_bytes()
                if not raw:
                    continue
                arr, sr = decode_raw_bytes(raw)
                if arr is None or arr.size == 0:
                    continue
                out_wav = wav_dir / f"{tag}_{cnt:06d}.wav"
                dur = save_16k(arr, sr, out_wav)
                if dur > 0:
                    all_records.append(
                        {"audio_filepath": str(out_wav), "duration": dur, "text": text, "source": tag}
                    )
                    hrs += dur / 3600.0
                    cnt += 1
                    if cnt % 2000 == 0:
                        print(f"  {tag} progress: {cnt} clips ({hrs:.2f} hrs)")
            print(f"Loaded {tag}: {cnt} clips ({hrs:.2f} hrs)")
        except Exception as exc:
            print(f"WARNING: SKNahin {split_name} failed: {exc}")

    stream_sknahin("commonvoice", "sknahin_cv", cv_hours)
    stream_sknahin("gali", "sknahin_gali", gali_hours)

    # Re-split cleanly per source
    random.seed(42)
    by_src = defaultdict(list)
    for r in all_records:
        by_src[r["source"]].append(r)

    train_records, val_records = [], []
    for src, items in by_src.items():
        random.shuffle(items)
        n_val = min(300, max(25, int(0.04 * len(items))))
        val_records.extend(items[:n_val])
        train_records.extend(items[n_val:])

    random.shuffle(train_records)
    random.shuffle(val_records)

    def write_manifest(path: Path, recs: list[dict]):
        with path.open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(
                    json.dumps(
                        {
                            "audio_filepath": r["audio_filepath"],
                            "duration": r["duration"],
                            "text": r["text"],
                            "source": r["source"],
                            "lang": "en",
                            "language": "en",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    write_manifest(data_dir / "train_manifest.json", train_records)
    write_manifest(data_dir / "val_manifest.json", val_records)

    # Rebuild balanced 2,048-token Bangla + English BPE tokenizer
    bn_lines = [r["text"] for r in train_records if r["source"] in ("regspeech12", "openslr_bn", "sknahin_cv", "sknahin_gali")]
    cm_lines = [r["text"] for r in train_records if r["source"] in ("codemix_fayez", "codemix_medibeng")]
    en_lines = [r["text"] for r in train_records if r["source"] == "fleurs_en"]
    target_n = max(len(bn_lines), 1000)

    def upsample(lines, n):
        return (lines * ((n // len(lines)) + 1))[:n] if lines else []

    corpus_lines = upsample(bn_lines, target_n) + upsample(cm_lines, target_n) + upsample(en_lines, int(target_n * 0.8))
    corpus_file = data_dir / "bpe_corpus.txt"
    corpus_file.write_text("\n".join(corpus_lines), encoding="utf-8")

    spm.SentencePieceTrainer.train(
        input=str(corpus_file),
        model_prefix=str(tok_dir / "tokenizer"),
        model_type="bpe",
        vocab_size=CFG["vocab_size"],
        character_coverage=1.0,
        normalization_rule_name="identity",
        split_digits=True,
        remove_extra_whitespaces=True,
        byte_fallback=False,
    )
    sp = spm.SentencePieceProcessor(model_file=str(tok_dir / "tokenizer.model"))
    (tok_dir / "vocab.txt").write_text(
        "\n".join(sp.id_to_piece(i) for i in range(sp.get_piece_size())) + "\n", encoding="utf-8"
    )

    total_hrs = round(sum(r["duration"] for r in all_records) / 3600.0, 2)
    summary = {
        "total_clips": len(all_records),
        "total_hours": total_hrs,
        "train_clips": len(train_records),
        "val_clips": len(val_records),
        "by_source_hours": {
            src: round(sum(x["duration"] for x in items) / 3600.0, 2) for src, items in by_src.items()
        },
        "vocab_size": sp.get_piece_size(),
    }
    (data_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    vol.commit()
    print("\nAppended SKNahin & committed to Modal Volume! Summary:\n", json.dumps(summary, indent=2))


@app.function(image=cpu_image, volumes={VOL_MOUNT: vol})
def show_results() -> None:
    """Print dataset summary, training progress, and evaluation report from ANY PC."""
    from pathlib import Path

    vol.reload()
    data_summary = Path(VOL_MOUNT) / "data" / "dataset_summary.json"
    metrics_file = Path(VOL_MOUNT) / "outputs" / "metrics.jsonl"
    eval_file = Path(VOL_MOUNT) / "outputs" / "eval_predictions.txt"

    if data_summary.exists():
        print("=== DATASET SUMMARY ===")
        print(data_summary.read_text(encoding="utf-8"))
    if metrics_file.exists():
        print("\n=== TRAINING METRICS (LAST 25 CHECKPOINTS) ===")
        lines = metrics_file.read_text(encoding="utf-8").splitlines()
        print("\n".join(lines[-25:]))
    if eval_file.exists():
        print("\n" + eval_file.read_text(encoding="utf-8"))
    if not any(p.exists() for p in (data_summary, metrics_file, eval_file)):
        print("No outputs yet in volume:", VOL_NAME)
