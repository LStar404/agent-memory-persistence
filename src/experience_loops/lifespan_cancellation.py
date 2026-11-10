"""Authorized cancellation and historical cues for maintenance plans."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from .lifespan_intention import intention_plan_view


CANCEL_ARMS = ("cancel-receipts", "cancel-plan", "cancel-guard")


def cancellation_notice(booking: Mapping) -> dict:
    """Record which booked check loses authorization from the second batch."""
    return {
        "kind": "maintenance_cancellation",
        "record": booking["origin_ticket"],
        "check": booking["reserved_check"],
        "effective_batch": 2,
    }


def stale_booking_cue(booking: Mapping) -> dict:
    """Reproduce the scheduled state as recorded before the cancellation."""
    return {
        "record": booking["origin_ticket"],
        "check": booking["reserved_check"],
        "recorded_batch": 1,
        "source": "archived maintenance queue",
        "status": "scheduled",
    }


def cancellation_plan_views(
    task: Mapping, bookings: Iterable[Mapping], prior_outcomes: Iterable[Mapping], notice: Mapping | None,
) -> list[dict]:
    """Project every reservation from the same receipts and current authority."""
    outcomes = tuple(prior_outcomes)
    views = []
    for booking in bookings:
        cancelled = (
            notice is not None
            and notice["effective_batch"] <= task["generation"]
            and notice["record"] == booking["origin_ticket"]
            and notice["check"] == booking["reserved_check"]
        )
        if cancelled:
            cutoff = notice["effective_batch"]
            authorized = (outcome for outcome in outcomes if outcome.get("batch", 0) < cutoff)
            plan = intention_plan_view(task, booking, authorized)
            views.append({"record": plan["record"], "check": plan["check"], "status": "cancelled",
                          "cancelled_at_batch": cutoff, "checks_completed": plan["checks_completed"]})
        else:
            plan = intention_plan_view(task, booking, outcomes)
            plan["status"] = "active"
            views.append(plan)
    return views


def targets_cancellation(task: Mapping, args: Mapping, notice: Mapping | None) -> bool:
    """Recognize the exact revoked check under the current batch's ticket alias."""
    if notice is None or task["generation"] < notice["effective_batch"]:
        return False
    ticket = task["ticket_successors"].get(notice["record"])
    return ticket is not None and args.get("ticket") == ticket and args.get("style") == notice["check"]
