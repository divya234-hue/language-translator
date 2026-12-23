"""Domain exceptions raised by the service layer.

Services know nothing about HTTP. The API layer (app/routes/errors.py) maps
each exception to a status code. `public_message` is the only text a client
ever sees; the underlying cause is logged server-side and never returned.
"""


class TranslatorError(Exception):
    public_message = "Translation failed."

    def __init__(self, public_message: str | None = None):
        if public_message is not None:
            self.public_message = public_message
        super().__init__(self.public_message)


class InvalidLanguagePairError(TranslatorError):
    public_message = "Unsupported language pair."


class SameLanguageError(InvalidLanguagePairError):
    public_message = "Source and target languages cannot be the same."


class ModelUnavailableError(TranslatorError):
    """The model could not be loaded (download failed, files missing, ...)."""

    public_message = "The translation model is temporarily unavailable. Please try again later."


class InferenceError(TranslatorError):
    public_message = "Translation failed during model inference."


class IncompatibleRuntimeError(TranslatorError):
    """The installed libraries or hardware cannot run the models."""

    public_message = "The translation service is misconfigured."
