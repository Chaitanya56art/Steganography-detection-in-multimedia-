# stegdetect — Steganography Detection Toolkit

A Python toolkit for detecting LSB (Least Significant Bit) and related
steganography in images and audio, using classical statistical
steganalysis techniques.

## What it does

`stegdetect` analyzes an image or WAV audio file and estimates the
likelihood that it contains hidden data embedded via LSB substitution.
It does **not** decode or extract hidden payloads — it flags files as
worth further, deeper investigation.

### Detection techniques

**Images** (`stegdetect.ImageStegAnalyzer`):
| Technique | What it measures |
|---|---|
| Chi-square attack (Westfeld & Pfitzmann) | Whether the histogram's "pairs of values" look artificially equalized, a signature of sequential LSB embedding |
| RS (Regular-Singular) Analysis (Fridrich et al.) | Estimates embedding rate from how local pixel-group smoothness changes under LSB flipping |
| Sample Pair Analysis (simplified, SPA-inspired) | Estimates embedding rate from directional imbalance in adjacent-pixel-value pairs |
| LSB-plane entropy | How close to maximally random (1 bit) the LSB plane is |
| LSB-plane visualization | Extracts the raw bit-plane image for visual inspection |

**Audio** (`stegdetect.AudioStegAnalyzer`, WAV/PCM only):
| Technique | What it measures |
|---|---|
| Chi-square attack | Same idea as above, applied to PCM sample values |
| LSB entropy | Randomness of the LSB bitstream |
| LSB autocorrelation | Whether the LSB stream still carries the natural correlation structure of an unmodified waveform |

Each channel/file gets a **0–1 suspicion score** and a verdict:
`UNLIKELY` / `POSSIBLE (inconclusive)` / `LIKELY contains hidden data`.

## Important limitations (read before relying on this)

- These are classical **spatial/sample-domain LSB detectors**. They work
  well against simple sequential or randomly-scattered LSB substitution,
  which is what most beginner/hobbyist stego tools (steghide-lite
  clones, LSB-only scripts, some CTF challenges) actually use.
- They are **much weaker** against:
  - JPEG/DCT-domain steganography (F5, JSteg, OutGuess) — spatial LSB
    tests are unreliable on JPEG because compression itself perturbs
    LSBs. The tool will warn you when analyzing a JPEG.
  - Adaptive/matrix-encoding schemes designed specifically to evade
    chi-square/RS/SPA-style detectors.
  - Very low embedding rates (a few hidden bytes in a huge image).
- A **"LIKELY" verdict is not proof** — some natural images/audio
  legitimately produce elevated scores (e.g. heavily denoised or
  resampled images). Treat this as a triage/screening tool, not a
  legal or forensic conclusion.
- The Sample Pair Analysis implementation here is a **simplified,
  empirically-calibrated approximation**, not a certified reproduction
  of the original Dumitrescu–Wu–Wang closed-form estimator. See the
  docstring in `image_analysis.py` for details.

## Installation

```bash
pip install -r requirements.txt
```

Requires Python 3.9+.

## Quick start

```python
from stegdetect import ImageStegAnalyzer, AudioStegAnalyzer

report = ImageStegAnalyzer("photo.png").analyze()
print(report.summary())

report = AudioStegAnalyzer("clip.wav").analyze()
print(report.summary())
```

### Command line

```bash
# Analyze a single image
python -m stegdetect.cli analyze-image photo.png

# ...and save LSB-plane visualizations for visual inspection
python -m stegdetect.cli analyze-image photo.png --save-lsb out/

# Analyze a WAV file
python -m stegdetect.cli analyze-audio clip.wav

# Batch-scan a folder
python -m stegdetect.cli batch ./my_images/ --type image
python -m stegdetect.cli batch ./my_audio/  --type audio
```

Exit code is `1` if anything scores "LIKELY", `0` otherwise — handy for
scripting/CI screening.

### JSON output

```python
from stegdetect.utils import report_to_json
print(report_to_json(report))
```

## Demo

`examples/example_usage.py` generates a synthetic clean image + WAV
file, embeds a realistic (high-entropy, encryption-like) payload via
sequential LSB, and runs the full detection suite on both so you can
see the before/after difference:

```bash
python examples/example_usage.py
```

## Running tests

```bash
python tests/test_basic.py
# or, if you have pytest installed:
python -m pytest tests/ -v
```

## Project layout

```
steganography-detection/
├── stegdetect/
│   ├── __init__.py
│   ├── image_analysis.py   # ImageStegAnalyzer + all image detectors
│   ├── audio_analysis.py   # AudioStegAnalyzer + all audio detectors
│   ├── cli.py               # command-line interface
│   └── utils.py             # report -> dict/JSON helpers
├── examples/
│   └── example_usage.py     # end-to-end clean-vs-stego demo
├── tests/
│   └── test_basic.py        # regression tests with known ground truth
├── requirements.txt
└── README.md
```

## Why results won't always be black-and-white

Statistical steganalysis is inherently probabilistic. A "POSSIBLE
(inconclusive)" verdict is a legitimate, honest outcome — it means the
signals were elevated but not overwhelming, which is common for partial
embedding, small payloads, or images with unusual (but innocent)
statistical properties. Use the per-technique breakdown in the report,
not just the single overall score, when deciding whether to investigate
further.
