"""Authentication, user profile, email verification, and password reset schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field


PublicRoleName = Literal["developer", "researcher"]
AllRoleName = Literal["developer", "researcher", "admin"]
UserStatus = Literal["active", "suspended", "pending_verification"]


class UserRegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    full_name: str = Field(min_length=2, max_length=120)
    role: PublicRoleName = "developer"

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "email": "dev@example.org",
                "password": "StrongPassw0rd!2026",
                "full_name": "Alex Rivera",
                "role": "developer",
            }
        }
    )


class UserLoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class TokenPairResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in_seconds: int


class RefreshTokenRequest(BaseModel):
    refresh_token: str = Field(min_length=10)


class LogoutRequest(BaseModel):
    refresh_token: Optional[str] = None


class EmailVerificationConfirmRequest(BaseModel):
    token: str = Field(min_length=10)


class PasswordResetRequest(BaseModel):
    email: EmailStr


class PasswordResetConfirmRequest(BaseModel):
    token: str = Field(min_length=10)
    new_password: str = Field(min_length=8, max_length=128)


class TokenIssuanceResponse(BaseModel):
    message: str
    token_dispatched: bool
    verification_token: Optional[str] = None  # Returned only in dev/test env for local verification flows


class UserProfileResponse(BaseModel):
    id: str
    email: EmailStr
    full_name: str
    role: str
    status: str
    is_active: bool
    is_verified: bool
    subscription_plan: str
    created_at: datetime


class UserUpdateProfileRequest(BaseModel):
    full_name: str = Field(min_length=2, max_length=120)
