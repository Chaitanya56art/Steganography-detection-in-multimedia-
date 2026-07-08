"""
cli.py

Command-line interface for stegdetect.

Usage:
    python -m stegdetect.cli analyze-image path/to/image.png
    python -m stegdetect.cli analyze-image path/to/image.png --save-lsb out_dir/
    python -m stegdetect.cli analyze-audio path/to/audio.wav
    python -m stegdetect.cli batch path/to/folder/ --type image
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List

from .image_analysis import ImageStegAnalyzer
from .audio_analysis import AudioStegAnalyzer

IMAGE_EXTS = {".png", ".bmp", ".tiff", ".tif", ".jpg", ".jpeg", ".gif"}
AUDIO_EXTS = {".wav"}


def analyze_image_cmd(args: argparse.Namespace) -> int:
    analyzer = ImageStegAnalyzer(args.path)
    report = analyzer.analyze()
    print(report.summary())

    if args.save_lsb:
        paths = analyzer.save_lsb_visualizations(args.save_lsb)
        print("\nLSB plane visualizations saved:")
        for ch, p in paths.items():
            print(f"  {ch}: {p}")

    return 1 if report.overall_score >= 0.65 else 0


def analyze_audio_cmd(args: argparse.Namespace) -> int:
    analyzer = AudioStegAnalyzer(args.path)
    report = analyzer.analyze()
    print(report.summary())
    return 1 if report.overall_score >= 0.65 else 0


def batch_cmd(args: argparse.Namespace) -> int:
    exts = IMAGE_EXTS if args.type == "image" else AUDIO_EXTS
    files: List[str] = []
    for root, _, filenames in os.walk(args.path):
        for fn in filenames:
            if os.path.splitext(fn)[1].lower() in exts:
                files.append(os.path.join(root, fn))

    if not files:
        print(f"No {args.type} files found under {args.path}")
        return 0

    flagged = 0
    for f in sorted(files):
        try:
            if args.type == "image":
                report = ImageStegAnalyzer(f).analyze()
            else:
                report = AudioStegAnalyzer(f).analyze()
            flag = "SUSPICIOUS" if report.overall_score >= 0.65 else (
                "MAYBE" if report.overall_score >= 0.40 else "clean"
            )
            if flag != "clean":
                flagged += 1
            print(f"{flag:>10}  {report.overall_score:.3f}  {f}")
        except Exception as e:  # noqa: BLE001
            print(f"     ERROR  ----  {f}  ({e})")

    print(f"\n{flagged} of {len(files)} files flagged as possible/likely steganography.")
    return 1 if flagged else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stegdetect", description="Steganography detection toolkit")
    sub = parser.add_subparsers(dest="command", required=True)

    p_img = sub.add_parser("analyze-image", help="Analyze a single image file")
    p_img.add_argument("path", help="Path to the image file")
    p_img.add_argument("--save-lsb", metavar="DIR", help="Save LSB-plane visualizations to DIR")
    p_img.set_defaults(func=analyze_image_cmd)

    p_aud = sub.add_parser("analyze-audio", help="Analyze a single WAV audio file")
    p_aud.add_argument("path", help="Path to the WAV file")
    p_aud.set_defaults(func=analyze_audio_cmd)

    p_batch = sub.add_parser("batch", help="Scan a folder of files")
    p_batch.add_argument("path", help="Folder to scan")
    p_batch.add_argument("--type", choices=["image", "audio"], default="image")
    p_batch.set_defaults(func=batch_cmd)

    return parser


def main(argv: List[str] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
