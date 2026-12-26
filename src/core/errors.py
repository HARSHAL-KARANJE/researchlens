# Domain errors. Services raise these; api/errors.py turns each into one HTTP status, so
# business logic never imports FastAPI and every route answers errors the same way.


class AppError(Exception):
    status = 500
    code = "internal_error"

    def __init__(self, message: str, **details):
        super().__init__(message)
        self.message = message
        self.details = details


class NotFound(AppError):
    # Also used for "exists but belongs to someone else": a 403 would reveal that it exists
    status, code = 404, "not_found"


class Conflict(AppError):
    status, code = 409, "conflict"


class InvalidInput(AppError):
    status, code = 422, "invalid_input"


class Unauthorized(AppError):
    status, code = 401, "unauthorized"


class Forbidden(AppError):
    status, code = 403, "forbidden"


class RateLimited(AppError):
    status, code = 429, "rate_limited"


class Unavailable(AppError):
    # A dependency is down (Ollama, Redis, Qdrant) or every slot is busy
    status, code = 503, "unavailable"


class PayloadTooLarge(AppError):
    status, code = 413, "payload_too_large"
