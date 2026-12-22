"""Custom error types for all PaperTrail model wrappers."""


class LLMError(Exception):
    """Base error for all model wrapper failures."""

    retryable: bool = False


class AuthenticationError(LLMError):
    """API key is missing or invalid."""


class InvalidRequestError(LLMError):
    """Request or parameter is invalid."""


class ContextLengthExceededError(LLMError):
    """Input is longer than the model's context limit."""


class ContentFilterError(LLMError):
    """Provider blocked the request or response."""


class UnsupportedFeatureError(LLMError):
    """Model does not support the requested feature."""


class RateLimitError(LLMError):
    """Provider throttled the request (safe to retry)."""

    retryable: bool = True

    def __init__(
        self,
        message: str = "Rate limit exceeded",
        retry_after: float | None = None,
    ):
        super().__init__(message)
        self.retry_after = retry_after


class ProviderUnavailableError(LLMError):
    """Provider 5xx, network failure, or timeout (safe to retry)."""

    retryable: bool = True