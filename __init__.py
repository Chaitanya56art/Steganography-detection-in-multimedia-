"""
stegdetect - A steganography detection toolkit for multimedia files.

Provides statistical and visual analysis techniques to detect the
presence of hidden data (steganography) in images and audio files.
"""

__version__ = "1.0.0"

from .image_analysis import ImageStegAnalyzer
from .audio_analysis import AudioStegAnalyzer

__all__ = ["ImageStegAnalyzer", "AudioStegAnalyzer"]
