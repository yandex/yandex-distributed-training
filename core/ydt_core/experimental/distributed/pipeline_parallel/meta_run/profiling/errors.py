class ProfilerError(Exception):
    """Base exception for profiler-related errors."""


class SnapshotLoadError(ProfilerError):
    """Exception raised when loading a memory snapshot fails."""


class ProfilerAnalysisError(ProfilerError):
    """Exception raised when profiler analysis fails."""
