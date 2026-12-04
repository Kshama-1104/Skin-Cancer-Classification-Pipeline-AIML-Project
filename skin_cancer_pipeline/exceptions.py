"""Domain-specific exception hierarchy for the skin cancer classification platform."""

from __future__ import annotations


class PipelineError(Exception):
    """Base exception for all pipeline errors."""


class ConfigurationError(PipelineError):
    """Raised when experiment, model, or optimizer configuration is invalid."""


class DatasetValidationError(PipelineError):
    """Raised when dataset directories, splits, or image files fail validation."""


class CheckpointError(PipelineError):
    """Raised when loading, exporting, or verifying a model checkpoint fails."""


class SecurityVerificationError(CheckpointError):
    """Raised when SHA-256 verification or safe weights_only deserialization fails."""


class ModelNotReadyError(PipelineError):
    """Raised when inference is requested while no verified model is available."""


class OptimizationError(PipelineError):
    """Raised when metaheuristic optimization configuration or execution fails."""
