"""Classification endpoints executing verified PyTorch models cleanly."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from sqlalchemy.orm import Session

from backend.app.api.deps import AuthPrincipal, enforce_api_usage_and_limits, get_db, get_settings_dep
from backend.app.core.config import Settings
from backend.app.schemas.models import ClassificationResponse
from backend.app.services.inference.service import PlatformInferenceManager, validate_and_decode_upload


router = APIRouter(prefix="/predictions", tags=["Predictions"])


@router.post("/classify", response_model=ClassificationResponse)
async def classify_image(
    request: Request,
    image: UploadFile = File(...),
    model_id: Optional[str] = Form(default=None),
    preprocess_mode: Optional[str] = Form(default=None),
    principal: AuthPrincipal = Depends(enforce_api_usage_and_limits),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> ClassificationResponse:
    """Classify an uploaded lesion image using a verified repository model."""
    raw_bytes = await image.read(settings.max_upload_bytes + 1)
    validated = validate_and_decode_upload(
        filename=image.filename,
        raw_bytes=raw_bytes,
        settings=settings,
    )
    manager: PlatformInferenceManager = request.app.state.inference_manager
    req_id = getattr(request.state, "request_id", "unknown")
    payload = manager.classify(
        db,
        user_id=principal.user.id,
        api_key_id=principal.api_key.id if principal.api_key else None,
        request_id=req_id,
        upload=validated,
        model_id=model_id,
        preprocess_override_mode=preprocess_mode,
    )
    return ClassificationResponse(**payload)
