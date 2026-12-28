"""Light-curve transit photometry feature extraction."""

from __future__ import annotations

from importlib.metadata import version as _metadata_version

__version__ = _metadata_version("shaula")

from .api import (
    STAGES,
    ExtractionResult,
    ProgressCallback,
    ProgressEvent,
    ResolvedTarget,
    StellarParameters,
    TargetNotFound,
    extract,
    extract_from_fits,
    resolve,
    validate_fits,
)
from .fits_input import FitsError, FitsInfo
from .timing import CandidateTiming

__all__ = [
    "STAGES",
    "CandidateTiming",
    "ExtractionResult",
    "FitsError",
    "FitsInfo",
    "ProgressCallback",
    "ProgressEvent",
    "ResolvedTarget",
    "StellarParameters",
    "TargetNotFound",
    "__version__",
    "extract",
    "extract_from_fits",
    "resolve",
    "validate_fits",
]
