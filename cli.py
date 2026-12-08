"""CLI tool to compare Indic-Transcribe-Core (INT4) and Indic-Transcribe-Flex/Mixed (4-bit)."""

from __future__ import annotations

import argparse
from asr_engine import CoreASR, FlexMixedASR, load_audio_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Indic-Transcribe Core vs Flex/Mixed ONNX models")
    parser.add_argument("audio", help="Path to audio file (wav, mp3, m4a, ogg, webm, flac)")
    parser.add_argument("--lang", default="bn", help="Language code (default: bn)")
    parser.add_argument(
        "--mode",
        default="mixed",
        choices=["mixed", "native", "romanized"],
        help="Output script mode (default: mixed for Bangla + English)",
    )
    parser.add_argument(
        "--model",
        default="both",
        choices=["both", "core", "flex"],
        help="Which model(s) to run (default: both)",
    )
    parser.add_argument("--threads", type=int, default=None, help="CPU threads for ONNX Runtime")
    args = parser.parse_args()

    audio = load_audio_file(args.audio)
    print(f"\nAudio: {args.audio} ({len(audio) / 16000:.2f}s) | lang={args.lang} | mode={args.mode}\n")

    if args.model in ("both", "core"):
        print("Loading Core (INT4)...")
        core = CoreASR(threads=args.threads)
        res = core.transcribe(audio, lang=args.lang, mode=args.mode)
        print(f"=== {res['model']} ({res['infer_sec']}s | RTF {res['rtf']}) ===")
        print(res["text"] or "(empty)")
        print()

    if args.model in ("both", "flex"):
        print("Loading Flex / Mixed (4-bit)...")
        flex = FlexMixedASR(threads=args.threads)
        res = flex.transcribe(audio, lang=args.lang, mode=args.mode)
        print(f"=== {res['model']} ({res['infer_sec']}s | RTF {res['rtf']}) ===")
        print(res["text"] or "(empty)")
        print()


if __name__ == "__main__":
    main()
