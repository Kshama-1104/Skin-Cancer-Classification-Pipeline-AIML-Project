"""Image preprocessing and enhancement endpoints."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import ValidationError

from backend.app.api.deps import AuthPrincipal, enforce_api_usage_and_limits, get_settings_dep
from backend.app.core.config import Settings
from backend.app.core.exceptions import ValidationPlatformError
from backend.app.schemas.optimization import (
    EnhanceImageRequest,
    EnhanceImageResponse,
    EnhancementMethodDescriptor,
    PreprocessResponse,
)
from backend.app.services.inference.service import validate_and_decode_upload
from backend.app.services.preprocessing.service import ImageProcessingService
from skin_cancer_pipeline.optimization.enhancement import EnhancementParams


router = APIRouter(prefix="/images", tags=["Image Processing"])


@router.get("/enhancement/methods", response_model=List[EnhancementMethodDescriptor])
def list_enhancement_methods(
    principal: AuthPrincipal = Depends(enforce_api_usage_and_limits),
) -> List[EnhancementMethodDescriptor]:
    del principal
    return [EnhancementMethodDescriptor(**m) for m in ImageProcessingService.list_enhancement_methods()]


@router.post("/preprocess", response_model=PreprocessResponse)
async def preprocess_image(
    request: Request,
    image: UploadFile = File(...),
    image_size: int = Form(default=224, ge=32, le=1024),
    resize_size: int = Form(default=256, ge=32, le=1024),
    mode: str = Form(default="resize_crop"),
    normalize_mode: str = Form(default="imagenet"),
    principal: AuthPrincipal = Depends(enforce_api_usage_and_limits),
    settings: Settings = Depends(get_settings_dep),
) -> PreprocessResponse:
    raw_bytes = await image.read(settings.max_upload_bytes + 1)
    validated = validate_and_decode_upload(filename=image.filename, raw_bytes=raw_bytes, settings=settings)
    svc: ImageProcessingService = request.app.state.image_service
    req_id = getattr(request.state, "request_id", "unknown")
    result = svc.preprocess(
        upload=validated,
        owner_public_id=principal.user.public_id,
        request_id=req_id,
        image_size=image_size,
        resize_size=resize_size,
        mode=mode,
        normalize_mode=normalize_mode,
    )
    return PreprocessResponse(**result)


@router.post("/enhance", response_model=EnhanceImageResponse)
async def enhance_image(
    request: Request,
    image: UploadFile = File(...),
    clahe_prob: float = Form(default=0.5),
    clahe_clip: float = Form(default=2.5),
    brightness: float = Form(default=1.05),
    contrast: float = Form(default=1.15),
    saturation: float = Form(default=1.0),
    hue: float = Form(default=0.0),
    blur_sigma: float = Form(default=0.2),
    sharpen: float = Form(default=0.6),
    noise_std: float = Form(default=0.0),
    unsharp_prob: float = Form(default=0.5),
    seed: int = Form(default=42),
    principal: AuthPrincipal = Depends(enforce_api_usage_and_limits),
    settings: Settings = Depends(get_settings_dep),
) -> EnhanceImageResponse:
    try:
        validated_params = EnhanceImageRequest(
            clahe_prob=clahe_prob,
            clahe_clip=clahe_clip,
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            hue=hue,
            blur_sigma=blur_sigma,
            sharpen=sharpen,
            noise_std=noise_std,
            unsharp_prob=unsharp_prob,
        )
    except ValidationError as exc:
        raise ValidationPlatformError(f"Invalid enhancement parameters: {exc}") from exc

    raw_bytes = await image.read(settings.max_upload_bytes + 1)
    validated_upload = validate_and_decode_upload(filename=image.filename, raw_bytes=raw_bytes, settings=settings)
    svc: ImageProcessingService = request.app.state.image_service
    req_id = getattr(request.state, "request_id", "unknown")
    params = EnhancementParams(**validated_params.model_dump())
    result = svc.enhance(
        upload=validated_upload,
        owner_public_id=principal.user.public_id,
        request_id=req_id,
        params=params,
        seed=seed,
    )
    return EnhanceImageResponse(**result)


@router.get("/artifacts/{artifact_id}")
def download_processed_artifact(
    artifact_id: str,
    request: Request,
    principal: AuthPrincipal = Depends(enforce_api_usage_and_limits),
) -> FileResponse:
    """Securely download an owner-scoped processed/enhanced PNG artifact."""
    svc: ImageProcessingService = request.app.state.image_service
    path = svc.resolve_owner_artifact(artifact_id, principal.user.public_id)
    return FileResponse(path=path, media_type="image/png", filename=f"{artifact_id}.png")
