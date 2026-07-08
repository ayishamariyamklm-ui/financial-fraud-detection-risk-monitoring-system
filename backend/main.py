"""FastAPI application entry point."""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from backend.api.routes import (
    batch_prediction,
    health,
    model_info,
    monitoring,
    prediction,
)
from backend.core.config import settings
from backend.core.exception_handler import register_exception_handlers
from backend.core.logging_config import setup_logging
from backend.services.model_loader import model_loader


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    logger.info("=" * 70)
    logger.info(f"🚀 Starting {settings.project_name} v{settings.version}")
    logger.info(f"🌍 Environment: {settings.environment}")
    logger.info("=" * 70)

    try:
        model_loader.load()
        logger.info(
            f"✅ Model: {model_loader.model_name} v{model_loader.model_version}"
        )
    except Exception as e:
        logger.error(f"❌ Model load failed: {e}")

    try:
        from backend.database.db_config import init_db

        init_db()
    except Exception as e:
        logger.warning(f"⚠️ DB init skipped: {e}")

    logger.info(f"✅ API ready at http://{settings.api_host}:{settings.api_port}")
    logger.info(f"📖 Docs at http://{settings.api_host}:{settings.api_port}/docs")

    yield
    logger.info("🛑 Shutting down")


app = FastAPI(
    title=settings.project_name,
    version=settings.version,
    description="🛡️ Real-time fraud detection API",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

register_exception_handlers(app)

app.include_router(health.router)
app.include_router(prediction.router)
app.include_router(batch_prediction.router)
app.include_router(model_info.router)
app.include_router(monitoring.router)


@app.get("/", tags=["Root"])
async def root():
    return {
        "name": settings.project_name,
        "version": settings.version,
        "status": "running",
        "docs": "/docs",
    }
