"""
image_analysis.py

Statistical and visual techniques for detecting LSB (Least Significant Bit)
and related steganography in raster images (PNG, BMP, TIFF, etc.).

Implemented detectors:
    1. LSB Plane Extraction / Visualization
    2. Chi-Square Attack (Westfeld & Pfitzmann)
    3. RS (Regular-Singular) Analysis (Fridrich et al.)
    4. Sample Pair Analysis / SPA (Dumitrescu et al.)
    5. Histogram / statistical anomaly checks
    6. Simple ensemble scoring that combines all signals

Notes
-----
- These are classical statistical steganalysis techniques. They are
  most effective against simple sequential/spatial LSB embedding and
  give weaker (but still informative) signals against more advanced
  or adaptive embedding schemes (e.g. F5, matrix encoding, or
  frequency-domain stego in JPEG).
- No method here can *decode* hidden content; they only estimate the
  probability/likelihood that hidden data is present.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy import stats


# --------------------------------------------------------------------------- #
# Result containers
# --------------------------------------------------------------------------- #

@dataclass
class ChannelResult:
    channel: str
    chi_square_p_value: Optional[float] = None
    rs_estimated_payload: Optional[float] = None
    spa_estimated_payload: Optional[float] = None
    lsb_entropy: Optional[float] = None
    verdict: str = "unknown"


@dataclass
class ImageAnalysisReport:
    filepath: str
    width: int
    height: int
    mode: str
    channel_results: List[ChannelResult] = field(default_factory=list)
    overall_score: float = 0.0
    overall_verdict: str = "unknown"
    notes: List[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"Steganalysis report for: {self.filepath}",
            f"Dimensions: {self.width}x{self.height}  Mode: {self.mode}",
            "-" * 60,
        ]
        for cr in self.channel_results:
            lines.append(f"Channel: {cr.channel}")
            lines.append(f"  Chi-square p-value        : {fmt(cr.chi_square_p_value)}")
            lines.append(f"  RS estimated payload (%)  : {fmt(cr.rs_estimated_payload)}")
            lines.append(f"  SPA estimated payload (%) : {fmt(cr.spa_estimated_payload)}")
            lines.append(f"  LSB-plane entropy (bits)  : {fmt(cr.lsb_entropy)}")
            lines.append(f"  Verdict                   : {cr.verdict}")
            lines.append("")
        lines.append(f"Overall suspicion score: {self.overall_score:.3f} / 1.0")
        lines.append(f"Overall verdict: {self.overall_verdict}")
        if self.notes:
            lines.append("")
            lines.append("Notes:")
            for n in self.notes:
                lines.append(f"  - {n}")
        return "\n".join(lines)


def fmt(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x:.4f}"


# --------------------------------------------------------------------------- #
# Main analyzer
# --------------------------------------------------------------------------- #

class ImageStegAnalyzer:
    """
    Analyze an image for signs of LSB-based steganography.

    Parameters
    ----------
    filepath : str
        Path to the image file (PNG/BMP/TIFF strongly preferred; JPEG
        is supported but LSB-style methods are unreliable on JPEG
        because of lossy DCT compression).
    """

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.image = Image.open(filepath)
        self.mode = self.image.mode
        self.width, self.height = self.image.size

        if self.image.format == "JPEG":
            self._is_jpeg = True
        else:
            self._is_jpeg = False

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def analyze(self, channels: Optional[List[str]] = None) -> ImageAnalysisReport:
        """
        Run the full detection suite across the requested channels.

        Parameters
        ----------
        channels : list of str, optional
            Which channels to analyze, e.g. ["R", "G", "B"]. Defaults
            to all channels present in the image.
        """
        arr = np.array(self.image.convert("RGB") if self.image.mode not in ("L", "RGB") else self.image)

        if arr.ndim == 2:
            channel_map = {"L": arr}
        else:
            channel_names = ["R", "G", "B"]
            channel_map = {name: arr[:, :, i] for i, name in enumerate(channel_names)}

        if channels:
            channel_map = {k: v for k, v in channel_map.items() if k in channels}

        report = ImageAnalysisReport(
            filepath=self.filepath, width=self.width, height=self.height, mode=self.mode
        )

        if self._is_jpeg:
            report.notes.append(
                "Source is JPEG: spatial-domain LSB tests are unreliable on lossy "
                "JPEG images because re-encoding/compression alters LSBs. Results "
                "for JPEG should be treated as low-confidence. Consider a DCT-domain "
                "analysis (e.g. F5/jsteg-specific detectors) for stronger signal."
            )

        channel_scores = []
        for name, channel_arr in channel_map.items():
            cr = self._analyze_channel(name, channel_arr)
            report.channel_results.append(cr)
            channel_scores.append(self._channel_suspicion_score(cr))

        report.overall_score = float(np.mean(channel_scores)) if channel_scores else 0.0
        report.overall_verdict = self._score_to_verdict(report.overall_score)

        return report

    # ------------------------------------------------------------------ #
    # Per-channel analysis
    # ------------------------------------------------------------------ #

    def _analyze_channel(self, name: str, channel: np.ndarray) -> ChannelResult:
        flat = channel.flatten()

        chi_p = self.chi_square_attack(flat)
        rs_payload = self.rs_analysis(channel)
        spa_payload = self.sample_pair_analysis(flat)
        lsb_ent = self.lsb_plane_entropy(channel)

        cr = ChannelResult(
            channel=name,
            chi_square_p_value=chi_p,
            rs_estimated_payload=rs_payload,
            spa_estimated_payload=spa_payload,
            lsb_entropy=lsb_ent,
        )
        cr.verdict = self._channel_verdict(cr)
        return cr

    # ------------------------------------------------------------------ #
    # 1. LSB plane extraction / visualization
    # ------------------------------------------------------------------ #

    def extract_lsb_plane(self, channel_name: str = "R") -> Image.Image:
        """
        Return a black/white image representing the least-significant-bit
        plane of the given channel. Hidden data often makes this plane
        look noisier / more random than a natural image's LSB plane
        (which usually has some residual structure).
        """
        arr = np.array(self.image.convert("RGB") if self.image.mode not in ("L", "RGB") else self.image)
        if arr.ndim == 2:
            channel = arr
        else:
            idx = {"R": 0, "G": 1, "B": 2}.get(channel_name, 0)
            channel = arr[:, :, idx]

        lsb = (channel & 1) * 255
        return Image.fromarray(lsb.astype(np.uint8))

    @staticmethod
    def lsb_plane_entropy(channel: np.ndarray) -> float:
        """
        Shannon entropy of the LSB plane. A plane close to 1.0 bit of
        entropy (maximally random) is consistent with, but not proof of,
        embedded encrypted/compressed data.
        """
        bits = (channel & 1).flatten()
        p1 = np.mean(bits)
        p0 = 1 - p1
        ent = 0.0
        for p in (p0, p1):
            if p > 0:
                ent -= p * math.log2(p)
        return ent

    # ------------------------------------------------------------------ #
    # 2. Chi-square attack (Westfeld & Pfitzmann, 1999)
    # ------------------------------------------------------------------ #

    @staticmethod
    def chi_square_attack(flat_channel: np.ndarray) -> float:
        """
        Classical chi-square test for sequential LSB embedding.

        Pixel values naturally form "pairs of values" (PoVs) that swap
        frequencies under LSB replacement, e.g. 2i and 2i+1. Sequential
        LSB embedding tends to equalize the frequencies within each
        pair. We compute a chi-square statistic comparing observed
        histogram counts to the expected (equalized) counts and return
        the p-value.

        A high p-value (close to 1.0) indicates the histogram is
        consistent with LSB embedding having occurred across (at least)
        the analyzed portion of the image. A low p-value indicates the
        histogram looks like an unmodified natural image.
        """
        hist, _ = np.histogram(flat_channel, bins=256, range=(0, 256))

        # Group into pairs of values (PoVs): (0,1), (2,3), ... (254,255)
        pairs = hist.reshape(-1, 2)
        observed_even = pairs[:, 0]
        observed_odd = pairs[:, 1]
        totals = observed_even + observed_odd

        # Expected count under the null hypothesis that embedding
        # equalized each pair: both bins get the pair average.
        expected = totals / 2.0

        # Avoid division by zero for empty pairs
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

    # ------------------------------------------------------------------ #
    # 3. RS (Regular-Singular) Analysis (Fridrich, Goljan, Du, 2001)
    # ------------------------------------------------------------------ #

    @staticmethod
    def rs_analysis(channel: np.ndarray, mask_group_size: int = 4) -> float:
        """
        Estimate the LSB embedding rate using RS analysis.

        The image is divided into small groups of adjacent pixels. A
        discrimination function measures local "smoothness". Groups are
        flipped by a mask and classified as Regular (R), Singular (S),
        or Unusable based on whether smoothness increases or decreases.
        Comparing R/S counts under the mask (M) and its inverse (-M)
        yields a quadratic equation whose root estimates the fraction
        of pixels carrying embedded (near-random) LSBs.

        Returns an estimated payload percentage (0-100). This is a
        simplified, single-direction (horizontal groups) implementation
        intended for detection/screening, not forensic-grade precision.
        """
        h, w = channel.shape
        arr = channel.astype(np.int32)

        # Build groups of `mask_group_size` horizontally adjacent pixels
        usable_w = (w // mask_group_size) * mask_group_size
        arr = arr[:, :usable_w]
        groups = arr.reshape(h, -1, mask_group_size)  # (h, n_groups, group_size)
        groups = groups.reshape(-1, mask_group_size)

        mask = np.array([1, 0, 1, 0][:mask_group_size])

        def discrimination(g: np.ndarray) -> np.ndarray:
            # sum of absolute differences between adjacent pixels in the group
            return np.sum(np.abs(np.diff(g.astype(np.int32), axis=1)), axis=1)

        def flip_lsb(values: np.ndarray, m: int) -> np.ndarray:
            if m == 1:
                # LSB flipping: 2k <-> 2k+1
                return values ^ 1
            return values  # m == 0 -> unchanged

        def apply_mask(g: np.ndarray, mask_vec: np.ndarray) -> np.ndarray:
            out = g.copy()
            for col in range(g.shape[1]):
                if mask_vec[col] == 1:
                    out[:, col] = flip_lsb(out[:, col], 1)
            return out

        f_orig = discrimination(groups)
        g_pos = apply_mask(groups, mask)
        f_pos = discrimination(g_pos)
        g_neg = apply_mask(groups, -mask + 1)  # inverse mask (1<->0 flip of which cols move)
        f_neg = discrimination(g_neg)

        r_pos = np.sum(f_pos > f_orig)
        s_pos = np.sum(f_pos < f_orig)
        r_neg = np.sum(f_neg > f_orig)
        s_neg = np.sum(f_neg < f_orig)

        total = groups.shape[0]
        if total == 0:
            return 0.0

        Rm = r_pos / total
        Sm = s_pos / total
        Rn = r_neg / total
        Sn = s_neg / total

        # Solve the RS quadratic (standard Fridrich et al. closed form):
        #   a*p^2 + b*p + c = 0
        d0 = Rm - Sm
        d1 = Rn - Sn
        a = 2 * (d0 + d1)
        b = d1 - d0 - 2 * d1
        c = d0 - d1

        if abs(a) < 1e-9:
            if abs(b) < 1e-9:
                return 0.0
            root = c / b if b != 0 else 0.0
            p = root
        else:
            disc = b * b - 4 * a * c
            if disc < 0:
                p = 0.0
            else:
                r1 = (-b + math.sqrt(disc)) / (2 * a)
                r2 = (-b - math.sqrt(disc)) / (2 * a)
                # choose the root closer to 0 that lies in a sane range
                candidates = [r for r in (r1, r2) if -1.0 <= r <= 1.0]
                p = min(candidates, key=abs) if candidates else 0.0

        estimated_fraction = max(0.0, min(1.0, abs(p)))
        return float(estimated_fraction * 100.0)

    # ------------------------------------------------------------------ #
    # 4. Sample Pair Analysis / SPA (Dumitrescu, Wu, Wang, 2003)
    # ------------------------------------------------------------------ #

    # Empirical calibration constant for the simplified SPA-style estimator
    # below (see docstring). Derived from Monte-Carlo trials on synthetic
    # natural-image-like data with known ground-truth embedding rates.
    _SPA_CALIBRATION_SLOPE = 0.111

    @staticmethod
    def sample_pair_analysis(flat_channel: np.ndarray) -> float:
        """
        Estimate embedding rate using a simplified Sample-Pair-Analysis-
        style statistic.

        This is inspired by Dumitrescu, Wu & Wang's Sample Pair Analysis
        (2003), which classifies adjacent-sample pairs (u, v) by how a
        potential LSB flip would change their ordering. The full SPA
        estimator solves an exact quadratic derived from trace-subset
        transition probabilities; this implementation instead uses the
        same pair classification but a simpler, empirically-calibrated
        linear estimator fit against synthetic ground-truth embedding
        rates. It is intentionally documented as an approximation rather
        than a certified reproduction of the original closed-form
        estimator, and is most useful as a second, independent signal
        alongside the chi-square attack and RS analysis rather than as a
        standalone, forensic-grade payload estimate.

        Returns estimated payload percentage (0-100).
        """
        x = flat_channel[:-1].astype(np.int64)
        y = flat_channel[1:].astype(np.int64)

        even_x = (x % 2) == 0
        odd_x = ~even_x

        # "Y1" pairs: LSB embedding tends to move values in a direction
        # consistent with (even, increasing) or (odd, decreasing).
        # "Y2" pairs: the opposite direction.
        # A natural, unembedded image has Y1 ~= Y2; embedding perturbs
        # the balance in a way that grows with embedding rate.
        Y1 = np.sum((even_x & (x < y)) | (odd_x & (x > y)))
        Y2 = np.sum((even_x & (x > y)) | (odd_x & (x < y)))

        total = Y1 + Y2
        if total == 0:
            return 0.0

        imbalance_ratio = abs(int(Y1) - int(Y2)) / total
        p_est = imbalance_ratio / ImageStegAnalyzer._SPA_CALIBRATION_SLOPE
        return float(max(0.0, min(1.0, p_est)) * 100.0)

    # ------------------------------------------------------------------ #
    # Scoring / verdicts
    # ------------------------------------------------------------------ #

    @staticmethod
    def _channel_suspicion_score(cr: ChannelResult) -> float:
        """
        Combine individual signals into a single 0-1 suspicion score
        for a channel using simple weighted heuristics.
        """
        score = 0.0
        weight_total = 0.0

        if cr.chi_square_p_value is not None:
            score += cr.chi_square_p_value * 0.35
            weight_total += 0.35

        if cr.rs_estimated_payload is not None:
            rs_norm = min(cr.rs_estimated_payload / 50.0, 1.0)  # >=50% payload -> max signal
            score += rs_norm * 0.30
            weight_total += 0.30

        if cr.spa_estimated_payload is not None:
            spa_norm = min(cr.spa_estimated_payload / 50.0, 1.0)
            score += spa_norm * 0.25
            weight_total += 0.25

        if cr.lsb_entropy is not None:
            # entropy close to 1.0 bit is mildly suspicious
            ent_norm = max(0.0, (cr.lsb_entropy - 0.95) / 0.05)
            ent_norm = min(ent_norm, 1.0)
            score += ent_norm * 0.10
            weight_total += 0.10

        return score / weight_total if weight_total > 0 else 0.0

    @staticmethod
    def _channel_verdict(cr: ChannelResult) -> str:
        s = ImageStegAnalyzer._channel_suspicion_score(cr)
        return ImageStegAnalyzer._score_to_verdict(s)

    @staticmethod
    def _score_to_verdict(score: float) -> str:
        if score >= 0.65:
            return "LIKELY contains hidden data"
        elif score >= 0.40:
            return "POSSIBLE hidden data (inconclusive)"
        else:
            return "UNLIKELY to contain hidden data"

    # ------------------------------------------------------------------ #
    # Convenience: save visualizations
    # ------------------------------------------------------------------ #

    def save_lsb_visualizations(self, output_dir: str) -> Dict[str, str]:
        import os

        os.makedirs(output_dir, exist_ok=True)
        paths = {}

        if self.image.mode in ("L",):
            img = self.extract_lsb_plane("L")
            path = os.path.join(output_dir, "lsb_L.png")
            img.save(path)
            paths["L"] = path
        else:
            for ch in ("R", "G", "B"):
                img = self.extract_lsb_plane(ch)
                path = os.path.join(output_dir, f"lsb_{ch}.png")
                img.save(path)
                paths[ch] = path

        return paths
