"""Explicit failure classes used for trial classification."""


class AutotuneError(Exception):
    """Base class for expected application errors."""


class ConfigurationError(AutotuneError):
    """The study configuration violates its schema or immutable policy."""


class DiscoveryError(AutotuneError):
    """A required runtime capability could not be discovered."""


class UnsupportedError(AutotuneError):
    """The exact runtime does not support a requested capability."""


class PolicyViolation(AutotuneError):
    """A candidate violates an immutable study rule."""


class InfeasibleError(AutotuneError):
    """A candidate is valid in principle but cannot fit the current resources."""


class CommandError(AutotuneError):
    """An external command failed."""

    def __init__(self, message: str, *, exit_code: int | None = None) -> None:
        super().__init__(message)
        self.exit_code = exit_code


class StartupTimeout(AutotuneError):
    """The endpoint did not become ready within its deadline."""


class VerificationError(AutotuneError):
    """Study evidence or runtime verification failed for a non-candidate reason."""


class EffectiveStateMismatch(VerificationError):
    """The launched candidate deterministically violated its requested server state."""


class EndpointTransportError(AutotuneError):
    """The endpoint failed to provide a usable response; this is not candidate evidence."""


class BenchmarkError(AutotuneError):
    """The benchmark tool failed or produced malformed evidence."""


class RequestTimeout(AutotuneError):
    """A benchmark or endpoint request exceeded its configured deadline."""


class CorrectnessError(AutotuneError):
    """The endpoint response failed protocol or structural validation."""


class CleanupError(AutotuneError):
    """Owned resources could not be cleaned up safely."""


class EnvironmentChanged(AutotuneError):
    """A resumed study no longer has a compatible environment fingerprint."""


class EnvironmentBusy(AutotuneError):
    """Selected resources are contaminated; retry the same proposal later."""
