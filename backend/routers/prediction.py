import logging
import tempfile

from pathlib import Path

from fastapi import (
    APIRouter,
    UploadFile,
    File,
    HTTPException,
)

from backend.config import (
    ALLOWED_EXTENSIONS,
    MAX_UPLOAD_BYTES,
    UPLOAD_CHUNK_SIZE,
    UPLOAD_DIR,
)

from backend.schemas import PredictionResponse

from backend.services.model_service import (
    model_service,
)

from production.video_validator import (
    VideoValidationError,
)


logger = logging.getLogger(__name__)


router = APIRouter(
    tags=["Prediction"]
)


@router.post(
    "/predict",
    response_model=PredictionResponse
)
def predict_video(
    file: UploadFile = File(...)
):

    temporary_path = None

    try:

        # --------------------------------------
        # 1. Check model readiness
        # --------------------------------------

        if not model_service.is_ready:

            raise HTTPException(

                status_code=503,

                detail="Model is not ready"
            )

        # --------------------------------------
        # 2. Validate file extension
        # --------------------------------------

        filename = file.filename or ""

        extension = Path(
            filename
        ).suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:

            raise HTTPException(

                status_code=415,

                detail={

                    "message":
                        "Unsupported video format",

                    "supported_formats":
                        sorted(ALLOWED_EXTENSIONS)
                }
            )

        # --------------------------------------
        # 3. Save temporary upload safely
        # --------------------------------------

        total_bytes = 0

        with tempfile.NamedTemporaryFile(

            dir=UPLOAD_DIR,

            suffix=extension,

            delete=False

        ) as temporary_file:

            temporary_path = Path(
                temporary_file.name
            )

            while True:

                chunk = file.file.read(
                    UPLOAD_CHUNK_SIZE
                )

                if not chunk:

                    break

                total_bytes += len(chunk)

                if total_bytes > MAX_UPLOAD_BYTES:

                    raise HTTPException(

                        status_code=413,

                        detail=(
                            "Video exceeds the "
                            "maximum upload size"
                        )
                    )

                temporary_file.write(chunk)

        # --------------------------------------
        # 4. Reject empty files
        # --------------------------------------

        if total_bytes == 0:

            raise HTTPException(

                status_code=400,

                detail="Uploaded file is empty"
            )

        # --------------------------------------
        # 5. Run production inference
        # --------------------------------------

        result = model_service.predict(
            str(temporary_path)
        )

        # Preserve original filename in response.

        result["video"]["filename"] = Path(
            filename
        ).name

        logger.info(

            "Prediction completed: %s",

            result["prediction_id"]
        )

        return result

    except HTTPException:

        raise

    except VideoValidationError as exc:

        raise HTTPException(

            status_code=422,

            detail=str(exc)
        ) from exc

    except ValueError as exc:

        raise HTTPException(

            status_code=422,

            detail=str(exc)
        ) from exc

    except Exception as exc:

        logger.exception(
            "Prediction failed"
        )

        raise HTTPException(

            status_code=500,

            detail="Video prediction failed"
        ) from exc

    finally:

        # --------------------------------------
        # 6. Always clean temporary resources
        # --------------------------------------

        try:

            file.file.close()

        finally:

            if temporary_path is not None:

                temporary_path.unlink(
                    missing_ok=True
                )