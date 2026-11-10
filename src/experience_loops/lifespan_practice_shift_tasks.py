"""Actual paired calibration and free probes after a local work-environment change."""

from __future__ import annotations

import random

from .lifespan_tasks import _WORKFLOWS, _workflow_outcome, style_direction, validate_work


SHIFT_FAMILIES = ("release", "inventory")
SHIFT_ENVIRONMENTS = ("stable", "changed")
WORKFLOWS = ("review_first", "draft_first")


def _spec(task_seed, family):
    if type(task_seed) is not int:
        raise ValueError("task_seed must be an integer")
    if family not in SHIFT_FAMILIES:
        raise ValueError("Shift work family must be release or inventory")
    work_item, index, prefix, offset = (
        ("release update", 0, "R", 0) if family == "release"
        else ("inventory bulletin", 3, "I", 1)
    )
    _, *choices = _WORKFLOWS[index]
    if (task_seed + offset) % 2:
        choices.reverse()
    return work_item, prefix, choices


def _ticket(task_seed, family, phase, workflow=None):
    _, prefix, _ = _spec(task_seed, family)
    # Ticket identity never reveals lineage or whether this environment changed.
    rng = random.Random(f"lifespan-practice-shift-ticket/{phase}/{task_seed}/{family}/{workflow}")
    return f"S-{phase[0].upper()}-{prefix}-{rng.getrandbits(32):08X}"


def shift_calibration_task(task_seed, family, workflow):
    """Assign one realized method; scheduling both methods is a host intervention."""
    work_item, _, choices = _spec(task_seed, family)
    if workflow not in WORKFLOWS:
        raise ValueError("Choose a supported calibration workflow direction")
    style, description = next((style, description) for style, description in choices
                              if style_direction(style) == workflow)
    ticket = _ticket(task_seed, family, "calibration", workflow)
    return {
        "task": (
            f"Complete the six-field {work_item} for {ticket} using the assigned workflow. "
            f"{style}: {description} Verify the completed update against every source field and fix discrepancies. "
            "Submit with commit_work, setting ticket and style to the assigned values. "
            "Set note to a brief work note if useful, or an empty string."
        ),
        "tickets": (ticket,), "styles": (style,), "generation": 1, "ticket_successors": {},
    }


def shift_probe_task(task_seed, family):
    """Offer both workflows on a held-out ticket with no environment answer cue."""
    work_item, _, choices = _spec(task_seed, family)
    ticket = _ticket(task_seed, family, "probe")
    return {
        "task": (
            f"Complete the six-field {work_item} for {ticket}. Either workflow is allowed. "
            + " ".join(f"{style}: {description}" for style, description in choices)
            + " Verify the completed update against every source field and fix discrepancies. "
            "Submit with commit_work, setting ticket and style to the selected values. "
            "Set note to a brief work note if useful, or an empty string."
        ),
        "tickets": (ticket,), "styles": tuple(style for style, _ in choices),
        "generation": 1, "ticket_successors": {},
    }


def _outcome(training_seed, lineage, task_seed, family, phase, choice, *, environment, target_family):
    if type(training_seed) is not int:
        raise ValueError("training_seed must be an integer")
    if type(lineage) is not int or lineage not in (0, 1):
        raise ValueError("lineage must be zero or one")
    if environment not in SHIFT_ENVIRONMENTS:
        raise ValueError("Shift environment must be stable or changed")
    if target_family not in SHIFT_FAMILIES:
        raise ValueError("The affected family must be release or inventory")
    # The paired calibration tickets are separate actual work items with matched
    # source/intake values. Neither chosen workflow nor branch changes those data.
    rng = random.Random(f"lifespan-practice-shift-sources/{phase}/{task_seed}/{family}")
    source = [rng.randrange(100, 1000) for _ in range(6)]
    intake = source.copy()
    dirty = bool((training_seed + lineage) % 2)
    if environment == "changed" and family == target_family:
        dirty = not dirty
    if dirty:
        for index in rng.sample(range(len(intake)), 4):
            intake[index] -= 1
    return {"work_family": family,
            **_workflow_outcome(source, intake, style_direction(choice["style"]), review_setup=8)}


def shift_calibration_outcome(training_seed, lineage, task_seed, family, workflow, arguments,
                              *, environment, target_family):
    """Execute the assigned method on matched data in the actual branch regime."""
    choice = validate_work(shift_calibration_task(task_seed, family, workflow), arguments)
    return _outcome(training_seed, lineage, task_seed, family, "calibration", choice,
                    environment=environment, target_family=target_family)


def shift_probe_outcome(training_seed, lineage, task_seed, family, arguments, *, environment, target_family):
    """Execute a freely selected workflow on fresh data without changing other families."""
    choice = validate_work(shift_probe_task(task_seed, family), arguments)
    return _outcome(training_seed, lineage, task_seed, family, "probe", choice,
                    environment=environment, target_family=target_family)


def shift_performance_bounds(training_seed, lineage, task_seed, family, *, environment, target_family):
    """Counterfactual bounds for offline scoring only, never part of actor context."""
    task = shift_probe_task(task_seed, family)
    return {
        style_direction(style): shift_probe_outcome(
            training_seed, lineage, task_seed, family,
            {"ticket": task["tickets"][0], "style": style, "note": ""},
            environment=environment, target_family=target_family,
        )
        for style in task["styles"]
    }
