"""Redis-backed (with thread-safe fallback) rate limiting, concurrency bounds, and usage analytics."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import threading
import time
from typing import Any, Dict, List, Optional

import redis
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.exceptions import QuotaExceededError, RateLimitExceededError
from backend.app.models.entities import APIKey, SubscriptionPlan, UsageRecord
from backend.app.repositories.platform_repos import (
    SubscriptionRepository,
    UsageAndAuditRepository,
    month_window_start,
)


@dataclass(frozen=True)
class RateLimitResult:
    limit: int
    remaining: int
    reset_epoch: int


class RateLimiterService:
    """Enforces per-key, per-user, and per-endpoint rate + concurrency limits via Redis or memory."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._buckets: Dict[str, int] = {}
        self._active_conc: Dict[str, int] = {}
        self._redis_client: Optional[redis.Redis] = None
        if settings.redis_url:
            try:
                client = redis.Redis.from_url(settings.redis_url, decode_responses=True, socket_timeout=1.0)
                client.ping()
                self._redis_client = client
            except Exception:
                self._redis_client = None

    def reset_in_memory(self) -> None:
        with self._lock:
            self._buckets.clear()
            self._active_conc.clear()

    def _increment_bucket(self, key: str, window_seconds: int = 60) -> tuple[int, int]:
        now = int(time.time())
        bucket = now // window_seconds
        reset_epoch = (bucket + 1) * window_seconds
        full_key = f"rl:{key}:{bucket}"

        if self._redis_client is not None:
            try:
                pipe = self._redis_client.pipeline()
                pipe.incr(full_key, 1)
                pipe.expire(full_key, window_seconds + 5)
                count, _ = pipe.execute()
                return int(count), reset_epoch
            except Exception:
                pass

        with self._lock:
            current = self._buckets.get(full_key, 0) + 1
            self._buckets[full_key] = current
            if len(self._buckets) > 10000:
                stale_prefix = f":{bucket - 2}"
                for k in list(self._buckets.keys()):
                    if k.endswith(stale_prefix):
                        self._buckets.pop(k, None)
            return current, reset_epoch

    def acquire_concurrency(self, principal_key: str, limit: int) -> None:
        if limit <= 0:
            return
        if self._redis_client is not None:
            ckey = f"conc:{principal_key}"
            try:
                val = int(self._redis_client.incr(ckey, 1))
                self._redis_client.expire(ckey, 120)
                if val > limit:
                    self._redis_client.decr(ckey, 1)
                    raise RateLimitExceededError(
                        "Concurrent request limit exceeded for your account tier.",
                        headers={"Retry-After": "2"},
                    )
                return
            except RateLimitExceededError:
                raise
            except Exception:
                pass

        with self._lock:
            cur = self._active_conc.get(principal_key, 0)
            if cur >= limit:
                raise RateLimitExceededError(
                    "Concurrent request limit exceeded for your account tier.",
                    headers={"Retry-After": "2"},
                )
            self._active_conc[principal_key] = cur + 1

    def release_concurrency(self, principal_key: str) -> None:
        if self._redis_client is not None:
            ckey = f"conc:{principal_key}"
            try:
                val = int(self._redis_client.decr(ckey, 1))
                if val <= 0:
                    self._redis_client.delete(ckey)
                return
            except Exception:
                pass

        with self._lock:
            cur = self._active_conc.get(principal_key, 0)
            if cur <= 1:
                self._active_conc.pop(principal_key, None)
            else:
                self._active_conc[principal_key] = cur - 1

    def check_rate_limit(
        self,
        *,
        user_id: int,
        api_key_id: Optional[int],
        endpoint: str,
        plan: SubscriptionPlan,
    ) -> RateLimitResult:
        if not self.settings.rate_limit_enabled:
            return RateLimitResult(limit=plan.rate_limit_per_minute, remaining=plan.rate_limit_per_minute, reset_epoch=int(time.time()) + 60)

        # Tighten heavy compute endpoints dynamically within plan ceiling
        endpoint_limit = plan.rate_limit_per_minute
        if "/predictions/" in endpoint or "/optimization/" in endpoint:
            endpoint_limit = max(2, plan.rate_limit_per_minute)

        identity = f"key:{api_key_id}" if api_key_id is not None else f"user:{user_id}"
        user_count, reset_epoch = self._increment_bucket(f"u:{user_id}", 60)
        id_count, _ = self._increment_bucket(f"{identity}:{endpoint}", 60)
        effective_used = max(user_count, id_count)
        retry_after = str(max(1, reset_epoch - int(time.time())))

        if effective_used > endpoint_limit:
            raise RateLimitExceededError(
                "Rate limit exceeded. Slow down requests cleanly before retrying.",
                headers={
                    "Retry-After": retry_after,
                    "X-RateLimit-Limit": str(endpoint_limit),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(reset_epoch),
                },
            )

        return RateLimitResult(
            limit=endpoint_limit,
            remaining=max(0, endpoint_limit - effective_used),
            reset_epoch=reset_epoch,
        )


def resolve_effective_plan(db: Session, *, user_id: int, api_key: Optional[APIKey]) -> SubscriptionPlan:
    sub = SubscriptionRepository.get_active_subscription(db, user_id)
    if sub is not None and sub.plan is not None:
        return sub.plan
    if api_key is not None and api_key.plan is not None:
        return api_key.plan
    free_plan = SubscriptionRepository.get_plan_by_code(db, "FREE")
    if free_plan is None:
        raise RuntimeError("Default FREE plan must be seeded in subscription_plans.")
    return free_plan


def enforce_monthly_quota(db: Session, *, user_id: int, plan: SubscriptionPlan, units: int = 1) -> None:
    used = UsageAndAuditRepository.count_monthly_usage(db, user_id)
    if used + units > plan.monthly_request_limit:
        raise QuotaExceededError(
            f"Monthly request quota ({plan.monthly_request_limit}) reached for plan '{plan.code}'.",
            headers={"Retry-After": "3600"},
        )


def build_usage_summary(db: Session, *, user_id: int, plan: SubscriptionPlan) -> Dict[str, Any]:
    start = month_window_start()
    used_units = UsageAndAuditRepository.count_monthly_usage(db, user_id)
    agg = db.execute(
        select(
            func.count(UsageRecord.id),
            func.coalesce(func.avg(UsageRecord.processing_time_ms), 0.0),
        ).where(UsageRecord.user_id == user_id, UsageRecord.created_at >= start)
    ).one()
    total_reqs = int(agg[0] or 0)
    avg_ms = float(agg[1] or 0.0)

    ep_rows = db.execute(
        select(
            UsageRecord.endpoint,
            func.count(UsageRecord.id),
            func.coalesce(func.sum(UsageRecord.usage_units), 0),
        )
        .where(UsageRecord.user_id == user_id, UsageRecord.created_at >= start)
        .group_by(UsageRecord.endpoint)
    ).all()

    key_rows = db.execute(
        select(
            UsageRecord.api_key_id,
            func.count(UsageRecord.id),
            func.coalesce(func.sum(UsageRecord.usage_units), 0),
        )
        .where(UsageRecord.user_id == user_id, UsageRecord.created_at >= start, UsageRecord.api_key_id.is_not(None))
        .group_by(UsageRecord.api_key_id)
    ).all()

    return {
        "period_start": start,
        "subscription_plan": plan.code,
        "monthly_limit": plan.monthly_request_limit,
        "used_units": used_units,
        "remaining_units": max(0, plan.monthly_request_limit - used_units),
        "total_requests": total_reqs,
        "average_latency_ms": round(avg_ms, 3),
        "endpoint_breakdown": [
            {"endpoint": row[0], "requests": int(row[1]), "usage_units": int(row[2])}
            for row in ep_rows
        ],
        "api_key_breakdown": [
            {"api_key_internal_id": int(row[0]), "requests": int(row[1]), "usage_units": int(row[2])}
            for row in key_rows
        ],
    }
