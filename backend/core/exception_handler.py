"""Global exception handlers."""

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from loguru import logger
from starlette.exceptions import HTTPException as StarletteHTTPException


class FraudDetectionException(Exception):
    def __init__(self, message: str, status_code: int = 500):
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class ModelNotLoadedException(FraudDetectionException):
    def __init__(self, message: str = "Model not loaded"):
        super().__init__(message, 503)


class InvalidTransactionException(FraudDetectionException):
    def __init__(self, message: str = "Invalid transaction"):
        super().__init__(message, 400)


class PredictionException(FraudDetectionException):
    def __init__(self, message: str = "Prediction failed"):
        super().__init__(message, 500)


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(FraudDetectionException)
    async def fraud_handler(request: Request, exc: FraudDetectionException):
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "success": False,
                "error": exc.__class__.__name__,
                "message": exc.message,
            },
        )

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={
                "success": False,
                "error": "ValidationError",
                "details": exc.errors(),
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_handler(request: Request, exc: StarletteHTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={"success": False, "error": "HTTPException", "message": exc.detail},
        )

    @app.exception_handler(Exception)
    async def generic_handler(request: Request, exc: Exception):
        logger.exception(f"Unhandled: {exc}")
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": "InternalServerError",
                "message": "Unexpected error",
            },
        )

    logger.info("✅ Exception handlers registered")
