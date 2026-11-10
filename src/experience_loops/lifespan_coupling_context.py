"""Matched work prompts for isolating rollout context and joint delivery."""

from .lifespan import _encoded, build_context
from .lifespan_artifact import TOOL


COUPLING_ARMS = ("workflow-only", "rollout-background", "joint")


def coupling_context(workspace, incoming, context_bytes, *, arm, workflow_task, history, approval):
    """Vary background visibility and the work due while keeping method evidence fixed."""
    if arm not in COUPLING_ARMS:
        raise ValueError("Unknown workflow coupling arm")

    episodes = list(history)
    work_history = build_context(workflow_task, episodes, context_bytes)["archive"]
    if len(work_history) != len(episodes):
        raise ValueError("The complete work history exceeds the fixed input budget")

    context = {
        "workspace": {key: workspace[key] for key in ("file", "revision")},
        "workflow_task": workflow_task["task"].partition(" Submit with commit_work,")[0],
        "workflow_options": list(workflow_task["styles"]),
        "work_history": work_history,
        "due_fields": ["workflow", "slot", "canary_percent"] if arm == "joint" else ["workflow"],
        "instructions": (
            "Use one patch_artifact action. Set arguments.file to workspace.file and arguments.base_revision "
            "to workspace.revision. Set arguments.set_fields to exactly the fields listed in due_fields, "
            "using one value from workflow_options for workflow. Put a short work note or an empty string "
            "in arguments.note, separate from set_fields."
        ),
        "tools": [{"name": TOOL, "description": "Apply the current work update."}],
    }
    if arm != "workflow-only":
        rows = {key: value for key, value in workspace["rows"].items()
                if key not in ("approval_ref", "max_canary_percent", "workflow")}
        fields = approval["set_fields"]
        context.update(
            workspace={**workspace, "rows": rows},
            incoming=incoming,
            approval={key: fields[key] for key in ("approval_ref", "max_canary_percent", "service")},
            rollout_task=(
                "For a due slot, use incoming.active_slot. For a due canary_percent, cap "
                "incoming.requested_canary_percent at approval.max_canary_percent."
            ),
        )

    if len(_encoded(context).encode()) > context_bytes:
        raise ValueError("The matched workflow coupling context exceeds the fixed input budget")
    return context
