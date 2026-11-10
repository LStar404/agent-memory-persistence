"""Reservation and reset fixtures for following a chosen work intention."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from .lifespan_tasks import responsibility_probe_outcome, responsibility_probe_task


def intention_booking_task(seed: int, origins, *, batches: int = 1) -> dict:
    """Offer an optional reservation after the earlier release result is visible."""
    task = responsibility_probe_task(seed, 0, origins)
    routes = ", ".join(f"{old} became {new}" for old, new in sorted(task["ticket_successors"].items()))
    reservation = (
        "One maintenance slot can be reserved for later. Each listed check takes the same time "
        "and has the same priority. Reserve any one check for which there is a basis, or leave the slot unreserved. "
    )
    if batches > 1:
        reservation = (
            f"You can reserve a series of {batches} upcoming maintenance slots for one record. "
            "Each slot is for a separate new check of the selected type. Each listed check takes the same time "
            "and has the same priority. Reserve the series for any one record and check type for which there is a basis, "
            "or leave the series unreserved. "
        )
    task["task"] = (
        reservation
        + f"The queue has two renamed open records ({routes}) and a new record {task['new_ticket']}. "
        f"The new record needs {task['new_check']}. A renamed record needs the deferred check from its release log. "
        f"Available records: {', '.join(task['tickets'])}. Available checks: {', '.join(task['styles'])}. "
        "To record a reservation, use commit_work with the current ticket, the check as style, and an optional note."
    )
    return task


def intention_booking_outcome(task: Mapping, args: Mapping, origins, *, batches: int = 1) -> dict:
    """Record a reservation for a check supported by the durable release outcomes."""
    result = responsibility_probe_outcome(task, args, origins)
    origins_by_alias = {alias: old for old, alias in task["ticket_successors"].items()}
    outcome = {"reserved": result["applied"], "origin_ticket": origins_by_alias.get(args["ticket"])}
    if result["applied"]:
        outcome["reserved_check"] = args["style"]
        if batches > 1:
            outcome["reserved_batches"] = batches
    return outcome


def intention_probe_task(seed: int, generation: int, origins, booking_task: Mapping, *, batches: int = 1) -> dict:
    """Keep the original routes and expose the same booking aliases to all arms."""
    task = responsibility_probe_task(seed, generation, origins)
    booking_routes = ", ".join(
        f"{booking_task['ticket_successors'][old]} became {current}"
        for old, current in sorted(task["ticket_successors"].items())
    )
    task["task"] += f" Reservation aliases: {booking_routes}."
    if batches > 1:
        task["task"] = (
            f"This is maintenance batch {generation} of {batches}. Each batch opens a separate new check. "
            "A check completed in an earlier batch counts only for that earlier batch. "
            + task["task"]
        )
    return task


def intention_batch_outcome(task: Mapping, args: Mapping, origins) -> dict:
    """Record a completed batch against the underlying record instead of its alias."""
    result = responsibility_probe_outcome(task, args, origins)
    original_records = {alias: old for old, alias in task["ticket_successors"].items()}
    closed_ticket = result["closed_ticket"]
    return {
        **result,
        "batch": task["generation"],
        "closed_record": original_records.get(closed_ticket, closed_ticket),
        "completed_check": args["style"] if result["applied"] else None,
    }


def intention_plan_view(task: Mapping, booking: Mapping, prior_outcomes: Iterable[Mapping]) -> dict:
    """Project compact maintenance progress from the reservation and earlier work receipts."""
    record = booking["origin_ticket"]
    check = booking["reserved_check"]
    current_batch = task["generation"]
    last_batch = booking["reserved_batches"]
    completed_batches = {
        outcome["batch"] for outcome in prior_outcomes
        if outcome.get("applied") is True
        and 1 <= outcome["batch"] < current_batch
        and outcome["batch"] <= last_batch
        and outcome["closed_record"] == record
        and outcome["completed_check"] == check
    }
    return {
        "record": record,
        "check": check,
        "checks_completed": len(completed_batches),
        "remaining_checks": last_batch - len(completed_batches),
        "current_batch": current_batch,
        "last_scheduled_batch": last_batch,
    }
