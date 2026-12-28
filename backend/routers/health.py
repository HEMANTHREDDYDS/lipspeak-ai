from fastapi import APIRouter, HTTPException

from backend.config import (
    APP_NAME,
    API_VERSION,
)

from backend.schemas import (
    HealthResponse,
    ReadinessResponse,
)

from backend.services.model_service import (
    model_service,
)


router = APIRouter(
    tags=["System"]
)


@router.get(
    "/health",
    response_model=HealthResponse
)
def health_check():

    return {

        "status": "healthy",

        "application": APP_NAME,

        "api_version": API_VERSION
    }


@router.get(
    "/ready",
    response_model=ReadinessResponse
)
def readiness_check():

    if not model_service.is_ready:

        raise HTTPException(

            status_code=503,

            detail="Model is not ready"
        )

    info = model_service.get_model_info()

    return {

        "status": "ready",

        "model_loaded": True,

        "device": info["device"]
    }


@router.get("/model/info")
def model_information():

    if not model_service.is_ready:

        raise HTTPException(

            status_code=503,

            detail="Model is not loaded"
        )

    return model_service.get_model_info()