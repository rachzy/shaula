"""Light-curve transit photometry feature extraction."""

from __future__ import annotations

from importlib.metadata import version as _metadata_version

__version__ = _metadata_version("shaula")

from .api import (  # noqa: E402  (version must be defined before api imports it)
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

__all__ = [
    "STAGES",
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
