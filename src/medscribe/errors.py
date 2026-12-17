"""Domain exceptions. Messages must never contain patient data (transcripts or completions)."""


class MedScribeError(Exception):
    """Base class for all MedScribe errors."""


class ASRError(MedScribeError):
    """Speech-to-text failure."""


class LLMError(MedScribeError):
    """LLM call failed. `status_code` is set for HTTP status errors."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class TruncatedOutputError(LLMError):
    """The model hit its token limit and the output was cut off."""


class SchemaError(MedScribeError):
    """Model output could not be made to conform to the SOAP schema."""


class QueueFullError(MedScribeError):
    """Too many unfinished jobs; the caller should retry later."""


class InputError(MedScribeError):
    """Invalid caller input (e.g. empty transcript, unsupported audio).

    `code` is the stable machine-readable error code and `status_code` the HTTP status the API maps it to.
    """

    def __init__(self, message: str, code: str = "invalid_input", status_code: int = 422):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class AuthError(MedScribeError):
    """Missing or invalid API key."""


class AuthNotConfiguredError(MedScribeError):
    """No API keys are configured and auth was not explicitly disabled."""


class RateLimitedError(MedScribeError):
    """The API key used up its requests for the current window; retry after `retry_after` seconds."""

    def __init__(self, message: str, retry_after: int):
        super().__init__(message)
        self.retry_after = retry_after
