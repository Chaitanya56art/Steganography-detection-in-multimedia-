"""
audio_analysis.py

Detection of LSB steganography in uncompressed WAV audio files.

Implemented detectors:
    1. LSB bit-plane extraction from PCM samples
    2. Chi-square attack adapted for audio sample pairs
    3. LSB entropy / randomness test
    4. Autocorrelation anomaly check (embedded data tends to reduce
       the natural autocorrelation of the LSB stream)
"""

from __future__ import annotations

import math
import wave
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from scipy import stats


@dataclass
class AudioAnalysisReport:
    filepath: str
    n_channels: int
    sample_width: int
    frame_rate: int
    n_frames: int
    chi_square_p_value: Optional[float] = None
    lsb_entropy: Optional[float] = None
    lsb_autocorrelation: Optional[float] = None
    overall_score: float = 0.0
    overall_verdict: str = "unknown"
    notes: List[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"Audio steganalysis report for: {self.filepath}",
            f"Channels: {self.n_channels}  Sample width: {self.sample_width} bytes  "
            f"Frame rate: {self.frame_rate} Hz  Frames: {self.n_frames}",
            "-" * 60,
            f"Chi-square p-value      : {fmt(self.chi_square_p_value)}",
            f"LSB entropy (bits)      : {fmt(self.lsb_entropy)}",
            f"LSB autocorrelation     : {fmt(self.lsb_autocorrelation)}",
            f"Overall suspicion score : {self.overall_score:.3f} / 1.0",
            f"Overall verdict         : {self.overall_verdict}",
        ]
        if self.notes:
            lines.append("")
            lines.append("Notes:")
            for n in self.notes:
                lines.append(f"  - {n}")
        return "\n".join(lines)


def fmt(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.4f}"


class AudioStegAnalyzer:
    """
    Analyze a WAV file for signs of LSB-based audio steganography.

    Only uncompressed PCM WAV files are supported. For compressed
    formats (MP3, AAC, OGG), spatial/sample-domain LSB analysis is not
    meaningful; convert to WAV first if you need to screen those.
    """

    def __init__(self, filepath: str):
        self.filepath = filepath
        with wave.open(filepath, "rb") as wf:
            self.n_channels = wf.getnchannels()
            self.sample_width = wf.getsampwidth()
            self.frame_rate = wf.getframerate()
            self.n_frames = wf.getnframes()
            raw = wf.readframes(self.n_frames)

        if self.sample_width == 1:
            dtype = np.uint8
        elif self.sample_width == 2:
            dtype = np.int16
        elif self.sample_width == 4:
            dtype = np.int32
        else:
            raise ValueError(f"Unsupported sample width: {self.sample_width} bytes")

        self.samples = np.frombuffer(raw, dtype=dtype)

    def analyze(self) -> AudioAnalysisReport:
        report = AudioAnalysisReport(
            filepath=self.filepath,
            n_channels=self.n_channels,
            sample_width=self.sample_width,
            frame_rate=self.frame_rate,
            n_frames=self.n_frames,
        )

        samples = self.samples.astype(np.int64)
        # Map to unsigned 0..(2^bits - 1) range for pairwise/histogram logic
        bits = self.sample_width * 8
        if self.sample_width != 1:
            samples = samples - samples.min()

        report.chi_square_p_value = self.chi_square_attack(samples, bits=min(bits, 16))
        report.lsb_entropy = self.lsb_entropy(samples)
        report.lsb_autocorrelation = self.lsb_autocorrelation(samples)

        score = self._suspicion_score(report)
        report.overall_score = score
        report.overall_verdict = self._score_to_verdict(score)

        if self.sample_width not in (1, 2):
            report.notes.append(
                f"Sample width of {self.sample_width} bytes is unusual; results may be "
                "less reliable than for standard 8-bit or 16-bit PCM audio."
            )

        return report

    # ------------------------------------------------------------------ #
    # Detectors
    # ------------------------------------------------------------------ #

    @staticmethod
    def chi_square_attack(samples: np.ndarray, bits: int = 16) -> float:
        """
        Chi-square test on sample value pairs-of-values, analogous to
        the image chi-square attack but applied to quantized audio
        sample magnitudes (using the low byte for >8-bit audio).
        """
        # Use low 8 bits for the histogram regardless of overall bit depth,
        # since LSB embedding operates on the least-significant bits.
        low_byte = (samples & 0xFF).astype(np.int64)
        hist, _ = np.histogram(low_byte, bins=256, range=(0, 256))

        pairs = hist.reshape(-1, 2)
        observed_even = pairs[:, 0]
        observed_odd = pairs[:, 1]
        totals = observed_even + observed_odd
        expected = totals / 2.0

        valid = totals > 0
        if not np.any(valid):
            return 0.0

        chi_sq = np.sum(
            ((observed_even[valid] - expected[valid]) ** 2) / np.maximum(expected[valid], 1e-9)
        )
        dof = int(np.sum(valid)) - 1
        if dof <= 0:
            return 0.0

        p_value = 1.0 - stats.chi2.cdf(chi_sq, dof)
        return float(p_value)

    @staticmethod
    def lsb_entropy(samples: np.ndarray) -> float:
        bits = (samples & 1).astype(np.float64)
        p1 = np.mean(bits)
        p0 = 1 - p1
        ent = 0.0
        for p in (p0, p1):
            if p > 0:
                ent -= p * math.log2(p)
        return float(ent)

    @staticmethod
    def lsb_autocorrelation(samples: np.ndarray, lag: int = 1) -> float:
        """
        Lag-1 autocorrelation of the LSB stream. Natural audio LSBs
        (dominated by quantization/dither noise) usually show low but
        non-zero autocorrelation reflecting the underlying waveform.
        A value very close to 0 across a large sample can indicate the
        LSB stream has been overwritten with high-entropy embedded
        data, which is close to white noise.
        """
        bits = (samples & 1).astype(np.float64)
        bits = bits - bits.mean()
        if len(bits) <= lag or np.all(bits == 0):
            return 0.0
        num = np.sum(bits[:-lag] * bits[lag:])
        den = np.sum(bits ** 2)
        if den == 0:
            return 0.0
        return float(num / den)

    # ------------------------------------------------------------------ #
    # Scoring
    # ------------------------------------------------------------------ #

    @staticmethod
    def _suspicion_score(report: AudioAnalysisReport) -> float:
        score = 0.0
        weight_total = 0.0

        if report.chi_square_p_value is not None:
            score += report.chi_square_p_value * 0.5
            weight_total += 0.5

        if report.lsb_entropy is not None:
            ent_norm = max(0.0, (report.lsb_entropy - 0.95) / 0.05)
            ent_norm = min(ent_norm, 1.0)
            score += ent_norm * 0.3
            weight_total += 0.3

        if report.lsb_autocorrelation is not None:
            # very low |autocorrelation| is mildly suspicious
            autocorr_suspicion = max(0.0, 1.0 - abs(report.lsb_autocorrelation) * 10)
            score += autocorr_suspicion * 0.2
            weight_total += 0.2

        return score / weight_total if weight_total > 0 else 0.0

    @staticmethod
    def _score_to_verdict(score: float) -> str:
        if score >= 0.65:
            return "LIKELY contains hidden data"
        elif score >= 0.40:
            return "POSSIBLE hidden data (inconclusive)"
        else:
            return "UNLIKELY to contain hidden data"
