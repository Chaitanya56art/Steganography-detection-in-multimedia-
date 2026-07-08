"""
test_basic.py

Sanity/regression tests for stegdetect. These generate synthetic clean
and stego images/audio with a *known* embedding rate and check that:
  - clean media score low ("unlikely")
  - heavily embedded media score meaningfully higher than clean media
  - the library doesn't crash on edge cases (tiny images, grayscale, etc.)

Run with:
    python -m pytest tests/ -v
or:
    python tests/test_basic.py
"""

import os
import sys
import tempfile
import wave

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from stegdetect import ImageStegAnalyzer, AudioStegAnalyzer  # noqa: E402


def _make_test_image(path, size=(128, 128), seed=1):
    rng = np.random.default_rng(seed)
    raw = rng.normal(128, 70, size=(size[1], size[0]))
    base = gaussian_filter(raw, sigma=2)
    noise = rng.integers(-2, 3, size=(size[1], size[0]))
    channel = np.clip(base + noise, 0, 255).astype(np.uint8)
    rgb = np.stack([channel, np.roll(channel, 5, axis=0), np.roll(channel, -5, axis=1)], axis=-1)
    Image.fromarray(rgb, mode="RGB").save(path)


def _embed_random_payload(clean_path, stego_path, fraction, seed=2):
    rng = np.random.default_rng(seed)
    arr = np.array(Image.open(clean_path).convert("RGB"))
    flat = arr.reshape(-1)
    n = len(flat)
    k = int(n * fraction)
    bits = rng.integers(0, 2, size=k).astype(np.uint8)
    flat = flat.copy()
    flat[:k] = (flat[:k] & 0xFE) | bits
    Image.fromarray(flat.reshape(arr.shape).astype(np.uint8), mode="RGB").save(stego_path)


def test_clean_image_scores_low():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "clean.png")
        _make_test_image(path)
        report = ImageStegAnalyzer(path).analyze()
        assert report.overall_score < 0.5, f"Clean image scored too high: {report.overall_score}"
    print("test_clean_image_scores_low: PASS")


def test_heavily_embedded_image_scores_higher_than_clean():
    with tempfile.TemporaryDirectory() as d:
        clean = os.path.join(d, "clean.png")
        stego = os.path.join(d, "stego.png")
        _make_test_image(clean)
        _embed_random_payload(clean, stego, fraction=0.7)

        clean_report = ImageStegAnalyzer(clean).analyze()
        stego_report = ImageStegAnalyzer(stego).analyze()

        assert stego_report.overall_score > clean_report.overall_score, (
            f"Stego score ({stego_report.overall_score}) should exceed "
            f"clean score ({clean_report.overall_score})"
        )
    print("test_heavily_embedded_image_scores_higher_than_clean: PASS")


def test_chi_square_monotonic_in_embedding_rate():
    with tempfile.TemporaryDirectory() as d:
        clean = os.path.join(d, "clean.png")
        _make_test_image(clean, size=(200, 200))
        arr = np.array(Image.open(clean).convert("RGB"))
        flat_r = arr[:, :, 0].flatten()

        p_low = ImageStegAnalyzer.chi_square_attack(flat_r)

        rng = np.random.default_rng(3)
        k = int(len(flat_r) * 0.9)
        bits = rng.integers(0, 2, size=k).astype(np.uint8)
        stego = flat_r.copy()
        stego[:k] = (stego[:k] & 0xFE) | bits
        p_high = ImageStegAnalyzer.chi_square_attack(stego)

        assert p_high > p_low, f"Expected p-value to rise with embedding: {p_low} -> {p_high}"
    print("test_chi_square_monotonic_in_embedding_rate: PASS")


def test_grayscale_image_supported():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "gray.png")
        rng = np.random.default_rng(4)
        arr = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
        Image.fromarray(arr, mode="L").save(path)
        report = ImageStegAnalyzer(path).analyze()
        assert report.channel_results, "Expected at least one channel result for grayscale image"
    print("test_grayscale_image_supported: PASS")


def test_audio_clean_vs_stego():
    with tempfile.TemporaryDirectory() as d:
        clean_path = os.path.join(d, "clean.wav")
        stego_path = os.path.join(d, "stego.wav")

        rng = np.random.default_rng(5)
        rate = 8000
        t = np.linspace(0, 1, rate, endpoint=False)
        tone = (np.sin(2 * np.pi * 440 * t) * 8000).astype(np.int64)
        dither = rng.integers(-2, 3, size=tone.shape)
        samples = (tone + dither).astype(np.int16)

        with wave.open(clean_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(rate)
            wf.writeframes(samples.tobytes())

        k = int(len(samples) * 0.8)
        bits = rng.integers(0, 2, size=k).astype(np.int16)
        stego_samples = samples.copy()
        stego_samples[:k] = (stego_samples[:k] & ~1) | bits

        with wave.open(stego_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(rate)
            wf.writeframes(stego_samples.tobytes())

        clean_report = AudioStegAnalyzer(clean_path).analyze()
        stego_report = AudioStegAnalyzer(stego_path).analyze()

        assert stego_report.overall_score > clean_report.overall_score
    print("test_audio_clean_vs_stego: PASS")


def test_tiny_image_does_not_crash():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "tiny.png")
        arr = np.random.default_rng(6).integers(0, 256, size=(8, 8, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(path)
        report = ImageStegAnalyzer(path).analyze()
        assert report is not None
    print("test_tiny_image_does_not_crash: PASS")


def run_all():
    test_clean_image_scores_low()
    test_heavily_embedded_image_scores_higher_than_clean()
    test_chi_square_monotonic_in_embedding_rate()
    test_grayscale_image_supported()
    test_audio_clean_vs_stego()
    test_tiny_image_does_not_crash()
    print("\nAll tests passed.")


if __name__ == "__main__":
    run_all()
