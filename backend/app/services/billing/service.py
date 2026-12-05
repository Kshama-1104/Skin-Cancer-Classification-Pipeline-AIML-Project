"""Modular subscription & payment provider interfaces with HMAC-SHA256 webhook verification."""

from __future__ import annotations

from abc import ABC, abstractmethod
import hashlib
import hmac
import json
from typing import Any, Dict, List
import uuid

from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import AuthenticationError, NotFoundError, ValidationPlatformError
from backend.app.models.entities import BillingRecord, Subscription, SubscriptionPlan, User
from backend.app.repositories.platform_repos import (
    BillingRepository,
    SubscriptionRepository,
    UsageAndAuditRepository,
)


class PaymentProviderInterface(ABC):
    """Abstract interface for external payment gateways (Stripe, Razorpay, etc.)."""

    provider_name: str

    @abstractmethod
    def verify_webhook_signature(self, *, raw_body: bytes, signature_header: str, webhook_secret: str) -> bool:
        """Verify cryptographic webhook authenticity before honoring subscription transitions."""


class HMACPaymentProvider(PaymentProviderInterface):
    """HMAC-SHA256 webhook verifier compatible with standard gateway event signatures."""

    def __init__(self, provider_name: str) -> None:
        self.provider_name = provider_name

    def verify_webhook_signature(self, *, raw_body: bytes, signature_header: str, webhook_secret: str) -> bool:
        if not webhook_secret or not signature_header:
            return False
        expected = hmac.new(webhook_secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
        presented = signature_header.strip()
        if "=" in presented and presented.startswith("sha256="):
            presented = presented.split("=", 1)[1]
        return hmac.compare_digest(expected, presented)


PROVIDERS: Dict[str, PaymentProviderInterface] = {
    "stripe": HMACPaymentProvider("stripe"),
    "razorpay": HMACPaymentProvider("razorpay"),
}


class BillingPlatformService:
    """Manages plans, subscriptions, checkout intents, and verified billing webhooks."""

    @staticmethod
    def list_plans(db: Session) -> List[SubscriptionPlan]:
        return SubscriptionRepository.list_plans(db)

    @staticmethod
    def get_current_subscription(db: Session, *, user: User) -> Subscription:
        sub = SubscriptionRepository.get_active_subscription(db, user.id)
        if sub is None:
            free = SubscriptionRepository.get_plan_by_code(db, "FREE")
            if free is None:
                raise RuntimeError("FREE plan not seeded.")
            sub = SubscriptionRepository.assign_plan(db, user_id=user.id, plan=free)
        return sub

    @staticmethod
    def create_checkout_intent(
        db: Session,
        *,
        user: User,
        target_plan_code: str,
        provider: str,
    ) -> BillingRecord:
        plan = SubscriptionRepository.get_plan_by_code(db, target_plan_code)
        if plan is None or not plan.is_active:
            raise NotFoundError(f"Subscription plan '{target_plan_code}' not found or inactive.")
        if provider not in PROVIDERS:
            raise ValidationPlatformError(f"Unsupported payment provider '{provider}'.")

        sub = BillingPlatformService.get_current_subscription(db, user=user)
        # Never activate a paid plan directly from an unverified client request!
        rec = BillingRepository.create_billing_record(
            db,
            invoice_id=f"inv_{uuid.uuid4().hex[:16]}",
            subscription_id=sub.id,
            user_id=user.id,
            provider_name=provider,
            amount_cents=plan.price_cents_monthly,
            currency=plan.currency,
            status="pending",
            verified_signature=False,
            metadata_json={
                "target_plan_code": plan.code,
                "note": "Awaiting verified payment gateway webhook before plan activation.",
            },
        )
        db.flush()
        db.refresh(rec)
        return rec

    @staticmethod
    def process_verified_webhook(
        db: Session,
        *,
        provider: str,
        raw_body: bytes,
        signature_header: str,
        settings: Settings,
    ) -> BillingRecord:
        impl = PROVIDERS.get(provider)
        if impl is None:
            raise ValidationPlatformError(f"Unsupported payment provider '{provider}'.")
        if not impl.verify_webhook_signature(
            raw_body=raw_body,
            signature_header=signature_header,
            webhook_secret=settings.payment_webhook_secret,
        ):
            raise AuthenticationError("Invalid payment webhook signature.")

        try:
            event = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            raise ValidationPlatformError("Webhook payload must be valid JSON.") from exc

        event_id = str(event.get("event_id") or "")
        invoice_id = str(event.get("invoice_id") or "")
        event_status = str(event.get("status") or "paid")
        if not event_id or not invoice_id:
            raise ValidationPlatformError("Webhook requires non-empty 'event_id' and 'invoice_id'.")

        existing_event = BillingRepository.get_by_event_id(db, event_id)
        if existing_event is not None:
            return existing_event

        rec = BillingRepository.get_by_invoice_id(db, invoice_id)
        if rec is None:
            raise NotFoundError(f"Billing invoice '{invoice_id}' not found.")

        rec.provider_event_id = event_id
        rec.verified_signature = True
        rec.status = "paid" if event_status == "paid" else "failed"

        if rec.status == "paid":
            target_code = str((rec.metadata_json or {}).get("target_plan_code") or "DEVELOPER")
            plan = SubscriptionRepository.get_plan_by_code(db, target_code)
            if plan is not None:
                SubscriptionRepository.assign_plan(
                    db,
                    user_id=rec.user_id,
                    plan=plan,
                    provider_name=provider,
                    provider_subscription_id=str(event.get("provider_subscription_id") or event_id),
                )

        UsageAndAuditRepository.add_audit_log(
            db,
            actor_user_id=rec.user_id,
            action="billing.webhook_processed",
            resource_type="billing_record",
            resource_id=rec.invoice_id,
            status=rec.status,
            details={"provider": provider, "event_id": event_id},
        )
        db.flush()
        db.refresh(rec)
        return rec
