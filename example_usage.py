"""
example_usage.py

End-to-end demo:
  1. Generate a synthetic "clean" image.
  2. Generate a copy with a secret message embedded via sequential LSB.
  3. Run stegdetect on both and compare results.
  4. Do the same for a WAV audio file.

Run with:
    python examples/example_usage.py
"""

import os
import sys
import wave

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from stegdetect import ImageStegAnalyzer, AudioStegAnalyzer  # noqa: E402


def make_clean_image(path: str, size=(256, 256)):
    """
    Create a natural-photo-like test image: smooth low-frequency content
    (gradients + soft blobs) plus a *small* amount of sensor-noise-like
    dither. Real photographic images have highly structured, low-entropy
    LSB planes because neighboring pixels are correlated -- unlike a
    heavily-randomized synthetic image, which would already look
    "stego-like" and defeat the purpose of the demo.
    """
    rng = np.random.default_rng(42)
    # Gaussian-smoothed random field: mimics the smooth, continuous tonal
    # distribution of a real photograph (broad value range, populated
    # histogram) far better than a periodic sine pattern (which produces
    # artificial "clumps"/gaps in the histogram) or heavy oversmoothing
    # (which collapses the value range to only a couple dozen bins).
    raw = rng.normal(loc=128, scale=70, size=(size[1], size[0]))
    base = gaussian_filter(raw, sigma=2)
    # Small amount of sensor-noise-like dither, typical of real camera
    # sensor/quantization noise in a smooth image region.
    noise = rng.integers(-2, 3, size=(size[1], size[0]))
    channel = np.clip(base + noise, 0, 255).astype(np.uint8)
    rgb = np.stack(
        [channel, np.roll(channel, 10, axis=0), np.roll(channel, -10, axis=1)], axis=-1
    )
    Image.fromarray(rgb, mode="RGB").save(path)


def embed_lsb_payload(input_path: str, output_path: str, payload_bytes: bytes):
    """
    Embed raw bytes into the image using simple sequential LSB embedding.

    Note: real-world steganography payloads are almost always encrypted
    or compressed before embedding (so the hidden bits look statistically
    random). Statistical detectors like chi-square/RS/SPA are calibrated
    around that near-random-bit assumption. Embedding low-entropy plain
    text directly (without encryption) actually produces a *different*,
    non-random bit pattern that these classical detectors are not
    designed to flag -- which is itself a useful thing to understand
    about their limitations.
    """
    img = Image.open(input_path).convert("RGB")
    arr = np.array(img)
    flat = arr.reshape(-1, 3).reshape(-1).copy()

    bits = np.unpackbits(np.frombuffer(payload_bytes, dtype=np.uint8))

    if len(bits) > flat.size:
        raise ValueError("Payload too long for this image")

    flat[: len(bits)] = (flat[: len(bits)] & 0xFE) | bits

    stego_arr = flat.reshape(arr.shape)
    Image.fromarray(stego_arr.astype(np.uint8), mode="RGB").save(output_path)


def make_clean_wav(path: str, seconds=2, rate=8000):
    """
    Create a natural-sounding test tone: a few summed sinusoids (like a
    real musical note) plus a *tiny* amount of quantization dither
    (+-1 LSB), which is what real, unmodified 16-bit PCM audio looks
    like. A large synthetic dither would already randomize the LSB
    plane and make the "clean" file indistinguishable from a stego one.
    """
    rng = np.random.default_rng(7)
    t = np.linspace(0, seconds, int(rate * seconds), endpoint=False)
    tone = (
        np.sin(2 * np.pi * 440 * t) * 8000
        + np.sin(2 * np.pi * 880 * t) * 3000
        + np.sin(2 * np.pi * 1320 * t) * 1000
    )
    dither = rng.integers(-2, 3, size=tone.shape)
    samples = tone.astype(np.int64) + dither

    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(samples.astype(np.int16).tobytes())


def embed_lsb_audio(input_path: str, output_path: str, payload_bytes: bytes):
    with wave.open(input_path, "rb") as wf:
        params = wf.getparams()
        frames = wf.readframes(wf.getnframes())

    samples = np.frombuffer(frames, dtype=np.int16).copy()
    bits = np.unpackbits(np.frombuffer(payload_bytes, dtype=np.uint8))

    if len(bits) > len(samples):
        raise ValueError("Payload too long for this audio file")

    samples[: len(bits)] = (samples[: len(bits)] & ~1) | bits.astype(np.int16)

    with wave.open(output_path, "wb") as wf:
        wf.setparams(params)
        wf.writeframes(samples.tobytes())


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "..", "sample_data")
    os.makedirs(out_dir, exist_ok=True)

    clean_png = os.path.join(out_dir, "clean.png")
    stego_png = os.path.join(out_dir, "stego.png")
    clean_wav = os.path.join(out_dir, "clean.wav")
    stego_wav = os.path.join(out_dir, "stego.wav")

    rng = np.random.default_rng(123)

    print("Generating sample data...")
    make_clean_image(clean_png)
    # Fill ~60% of the image's LSB capacity with high-entropy bytes
    # (simulating a real encrypted payload) so the effect isn't diluted
    # by a large untouched region, and so the bit pattern matches what
    # chi-square/RS/SPA are actually designed to detect.
    img_capacity_bytes = (256 * 256 * 3) // 8
    img_payload = rng.integers(0, 256, size=int(img_capacity_bytes * 0.6), dtype=np.uint8).tobytes()
    embed_lsb_payload(clean_png, stego_png, img_payload)

    make_clean_wav(clean_wav)
    with wave.open(clean_wav, "rb") as wf:
        audio_capacity_bytes = wf.getnframes() // 8
    audio_payload = rng.integers(0, 256, size=int(audio_capacity_bytes * 0.6), dtype=np.uint8).tobytes()
    embed_lsb_audio(clean_wav, stego_wav, audio_payload)

    print("\n" + "=" * 70)
    print("IMAGE: clean.png")
    print("=" * 70)
    print(ImageStegAnalyzer(clean_png).analyze().summary())

    print("\n" + "=" * 70)
    print("IMAGE: stego.png (message embedded)")
    print("=" * 70)
    print(ImageStegAnalyzer(stego_png).analyze().summary())

    print("\n" + "=" * 70)
    print("AUDIO: clean.wav")
    print("=" * 70)
    print(AudioStegAnalyzer(clean_wav).analyze().summary())

    print("\n" + "=" * 70)
    print("AUDIO: stego.wav (message embedded)")
    print("=" * 70)
    print(AudioStegAnalyzer(stego_wav).analyze().summary())


if __name__ == "__main__":
    main()
