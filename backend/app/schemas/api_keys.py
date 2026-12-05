"""API key generation, listing, rotation, and revocation schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class APIKeyCreateRequest(BaseModel):
    name: str = Field(min_length=2, max_length=100)
    expires_in_days: Optional[int] = Field(default=None, ge=1, le=3650)

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "name": "production-mobile-app",
                "expires_in_days": 90,
            }
        }
    )


class APIKeySummaryResponse(BaseModel):
    id: str
    name: str
    key_prefix: str
    plan_code: Optional[str]
    is_active: bool
    usage_count: int
    expires_at: Optional[datetime]
    last_used_at: Optional[datetime]
    revoked_at: Optional[datetime]
    created_at: datetime


class APIKeyCreatedResponse(APIKeySummaryResponse):
    api_key: str = Field(description="Displayed ONCE upon creation or rotation. Store securely; never retrievable again.")
    warning: str = "Store this secret API key securely now. It will not be displayed again."
