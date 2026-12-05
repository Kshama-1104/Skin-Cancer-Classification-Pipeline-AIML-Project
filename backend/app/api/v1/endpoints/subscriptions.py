"""Subscription plans, billing history, checkout intents, and verified payment webhooks."""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, Header, Request, status
from sqlalchemy.orm import Session

from backend.app.api.deps import AuthPrincipal, enforce_api_usage_and_limits, get_db, get_settings_dep
from backend.app.core.config import Settings
from backend.app.repositories.platform_repos import BillingRepository
from backend.app.schemas.platform import (
    BillingRecordResponse,
    CheckoutIntentRequest,
    CheckoutIntentResponse,
    SubscriptionPlanResponse,
    SubscriptionResponse,
)
from backend.app.services.billing.service import BillingPlatformService


router = APIRouter(prefix="/subscriptions", tags=["Subscriptions & Billing"])


@router.get("/plans", response_model=List[SubscriptionPlanResponse])
def list_subscription_plans(db: Session = Depends(get_db)) -> List[SubscriptionPlanResponse]:
    """Publicly list available platform subscription tiers and quota limits."""
    return [
        SubscriptionPlanResponse(
            code=p.code,
            name=p.name,
            monthly_request_limit=p.monthly_request_limit,
            rate_limit_per_minute=p.rate_limit_per_minute,
            concurrent_limit=p.concurrent_limit,
            max_optimization_jobs_per_month=p.max_optimization_jobs_per_month,
            allow_research_endpoints=p.allow_research_endpoints,
            allow_optimization_endpoints=p.allow_optimization_endpoints,
            price_cents_monthly=p.price_cents_monthly,
            currency=p.currency,
            features=dict(p.features_json),
            is_active=p.is_active,
        )
        for p in BillingPlatformService.list_plans(db)
    ]


@router.get("/current", response_model=SubscriptionResponse)
def get_current_subscription(
    principal: AuthPrincipal = Depends(enforce_api_usage_and_limits),
    db: Session = Depends(get_db),
) -> SubscriptionResponse:
    sub = BillingPlatformService.get_current_subscription(db, user=principal.user)
    return SubscriptionResponse(
        plan_code=sub.plan.code,
        plan_name=sub.plan.name,
        status=sub.status,
        current_period_start=sub.current_period_start,
        current_period_end=sub.current_period_end,
        cancel_at_period_end=sub.cancel_at_period_end,
        provider_name=sub.provider_name,
        renewal_metadata=dict(sub.renewal_metadata),
    )


@router.post("/checkout-intent", response_model=CheckoutIntentResponse, status_code=status.HTTP_201_CREATED)
def create_checkout_intent(
    payload: CheckoutIntentRequest,
    principal: AuthPrincipal = Depends(enforce_api_usage_and_limits),
    db: Session = Depends(get_db),
) -> CheckoutIntentResponse:
    """Create a pending invoice record; paid plan activates ONLY via verified payment webhook."""
    rec = BillingPlatformService.create_checkout_intent(
        db,
        user=principal.user,
        target_plan_code=payload.target_plan_code,
        provider=payload.provider,
    )
    return CheckoutIntentResponse(
        invoice_id=rec.invoice_id,
        provider=rec.provider_name,
        target_plan_code=payload.target_plan_code,
        amount_cents=rec.amount_cents,
        currency=rec.currency,
        status=rec.status,
        message="Checkout intent created in 'pending' status. Plan upgrades activate only upon verified gateway webhook.",
    )


@router.get("/billing-history", response_model=List[BillingRecordResponse])
def list_billing_history(
    principal: AuthPrincipal = Depends(enforce_api_usage_and_limits),
    db: Session = Depends(get_db),
) -> List[BillingRecordResponse]:
    rows = BillingRepository.list_for_user(db, principal.user.id)
    return [
        BillingRecordResponse(
            invoice_id=r.invoice_id,
            provider_name=r.provider_name,
            amount_cents=r.amount_cents,
            currency=r.currency,
            status=r.status,
            verified_signature=r.verified_signature,
            created_at=r.created_at,
        )
        for r in rows
    ]


@router.post("/webhooks/{provider}", response_model=BillingRecordResponse)
async def handle_payment_webhook(
    provider: str,
    request: Request,
    x_webhook_signature: Optional[str] = Header(default=None, alias="X-Webhook-Signature"),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> BillingRecordResponse:
    """Verify payment provider HMAC-SHA256 webhook signature before activating paid plans."""
    raw_body = await request.body()
    rec = BillingPlatformService.process_verified_webhook(
        db,
        provider=provider,
        raw_body=raw_body,
        signature_header=x_webhook_signature or "",
        settings=settings,
    )
    return BillingRecordResponse(
        invoice_id=rec.invoice_id,
        provider_name=rec.provider_name,
        amount_cents=rec.amount_cents,
        currency=rec.currency,
        status=rec.status,
        verified_signature=rec.verified_signature,
        created_at=rec.created_at,
    )
