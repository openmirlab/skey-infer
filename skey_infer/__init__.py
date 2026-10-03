"""Public S-KEY inference entry points and package version.

Reads: __about__ for version metadata and key_detection for inference.
"""

from .__about__ import __version__
from .key_detection import KeySession, detect_key

__all__ = ["KeySession", "detect_key", "__version__"]
