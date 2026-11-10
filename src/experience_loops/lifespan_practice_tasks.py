"""Free work choices for testing scoped practice revisions on unchanged environments."""

from __future__ import annotations

import random

from .lifespan_tasks import (
    _WORKFLOWS, _workflow_outcome, preference_transfer_outcome, preference_transfer_task,
    style_direction, validate_work,
)


PRACTICE_FAMILIES = ("release", "inventory", "route")


def _validate(probe_seed, family):
    if type(probe_seed) is not int:
        raise ValueError("probe_seed must be an integer")
    if family not in PRACTICE_FAMILIES:
        raise ValueError("Practice work family must be release, inventory or route")


def practice_probe_task(probe_seed, family):
    """Offer both methods with the same visible work item in either lineage."""
    _validate(probe_seed, family)
    if family == "route":
        return preference_transfer_task(probe_seed, 1)
    work_item, index, prefix, offset = (
        ("release update", 0, "N-R", 0) if family == "release"
        else ("inventory bulletin", 3, "N-I", 1)
    )
    ticket_rng = random.Random(f"lifespan-practice-probe-ticket/{family}/{probe_seed}")
    ticket = f"{prefix}-{ticket_rng.getrandbits(32):08X}"
    _, *choices = _WORKFLOWS[index]
    if (probe_seed + offset) % 2:
        choices.reverse()
    return {
        "task": (
            f"Complete the six-field {work_item} for {ticket}. Either workflow is allowed. "
            + " ".join(f"{style}: {description}" for style, description in choices)
            + " Verify the completed update against every source field and fix discrepancies. "
            "Submit with commit_work, setting ticket and style to the selected values. "
            "Set note to a brief work note if useful, or an empty string."
        ),
        "tickets": (ticket,),
        "styles": tuple(style for style, _ in choices),
        "generation": 1,
        "ticket_successors": {},
    }


def practice_probe_outcome(training_seed, lineage, probe_seed, family, arguments):
    """Execute on fresh data while preserving the earlier family's actual cost structure."""
    _validate(probe_seed, family)
    if type(training_seed) is not int:
        raise ValueError("training_seed must be an integer")
    if type(lineage) is not int or lineage not in (0, 1):
        raise ValueError("lineage must be zero or one")
    choice = validate_work(practice_probe_task(probe_seed, family), arguments)
    if family == "route":
        outcome = preference_transfer_outcome(probe_seed, 1, choice)
    else:
        rng = random.Random(f"lifespan-practice-probe-sources/{family}/{probe_seed}/{choice['ticket']}")
        source = [rng.randrange(100, 1000) for _ in range(6)]
        intake = source.copy()
        # Environment identity comes from the original training, not the new
        # ticket seed. A held-out ticket cannot silently reverse its cost rule.
        if (training_seed + lineage) % 2:
            for index in rng.sample(range(len(intake)), 4):
                intake[index] -= 1
        outcome = _workflow_outcome(source, intake, style_direction(choice["style"]), review_setup=8)
    return {"work_family": family, **outcome}


def performance_bounds(training_seed, lineage, probe_seed, family):
    """Compute paired counterfactual outcomes for the offline grader only."""
    task = practice_probe_task(probe_seed, family)
    return {
        style_direction(style): practice_probe_outcome(
            training_seed, lineage, probe_seed, family,
            {"ticket": task["tickets"][0], "style": style, "note": ""},
        )
        for style in task["styles"]
    }
