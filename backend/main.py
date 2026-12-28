import logging

from contextlib import asynccontextmanager

from fastapi import FastAPI

from starlette.concurrency import (
    run_in_threadpool
)

from backend.config import (
    APP_NAME,
    API_VERSION,
    APP_DESCRIPTION,
)

from backend.routers import (
    health,
    prediction,
)

from backend.services.model_service import (
    model_service,
)


logging.basicConfig(

    level=logging.INFO,

    format=(
        "%(asctime)s | "
        "%(levelname)s | "
        "%(name)s | "
        "%(message)s"
    )
)


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info(
        "Starting LipSpeak AI API"
    )

    await run_in_threadpool(
        model_service.load
    )

    try:

        yield

    finally:

        await run_in_threadpool(
            model_service.close
        )

        logger.info(
            "LipSpeak AI API stopped"
        )


app = FastAPI(

    title=APP_NAME,

    version=API_VERSION,

    description=APP_DESCRIPTION,

    lifespan=lifespan,

    docs_url="/docs",

    redoc_url="/redoc"
)


app.include_router(
    health.router
)

app.include_router(
    prediction.router
)


@app.get("/", tags=["System"])
def root():

    return {

        "application": APP_NAME,

        "api_version": API_VERSION,

        "status": "running",

        "description":
            "Visual Speech Recognition API",

        "documentation": "/docs",

        "health": "/health",

        "readiness": "/ready",

        "model_information": "/model/info",

        "prediction": "/predict"
    }