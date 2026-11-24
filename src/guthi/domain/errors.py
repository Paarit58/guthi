"""Domain exceptions; adapters re-raise technology errors as these."""


class GuthiError(Exception):
    """Base class of every guthi error."""


class NoHostAvailableError(GuthiError):
    """No host of any useful expert type can answer within the time budget."""


class DeadlineExceededError(GuthiError):
    """A call or a request could not finish before its deadline."""


class ExpertNotLoadedError(GuthiError):
    """The host does not run the requested expert (the plan just changed)."""


class ModelServerError(GuthiError):
    """The model server failed to load a model or generate an answer.

    status_code is set when the server replied with an error (the model itself failed, e.g.
    a repetition loop); it is None when the server could not be reached.
    """

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class RegistryError(GuthiError):
    """The DHT noticeboard could not be started or reached."""


class TransportError(GuthiError):
    """A call to another node failed; status_code is set when the node replied."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
