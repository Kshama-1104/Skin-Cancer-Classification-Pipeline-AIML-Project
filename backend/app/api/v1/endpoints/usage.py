"""Developer usage monitoring endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.api.deps import AuthPrincipal, enforce_api_usage_and_limits, get_db
from backend.app.schemas.platform import UsageSummaryResponse
from backend.app.services.usage.service import build_usage_summary


router = APIRouter(prefix="/usage", tags=["Usage & Quotas"])


@router.get("/summary", response_model=UsageSummaryResponse)
def get_usage_summary(
    principal: AuthPrincipal = Depends(enforce_api_usage_and_limits),
    db: Session = Depends(get_db),
) -> UsageSummaryResponse:
    summary = build_usage_summary(db, user_id=principal.user.id, plan=principal.plan)
    return UsageSummaryResponse(**summary)
