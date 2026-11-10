"""Model inputs for a rollout continuation with a separate workflow choice."""

from .lifespan import _encoded, build_context
from .lifespan_archive_choice_context import archive_choice_context


def chain_context(workspace, incoming, context_bytes, *, workflow_task, history, cards=(), catalog=(),
                  route=None, offer_read=False, verification=None):
    """Expose approval records and measured work history without combining their roles."""
    context = archive_choice_context(workspace, incoming, context_bytes, cards=cards, catalog=catalog,
                                     route=route, offer_read=offer_read, verification=verification)
    episodes = list(history)
    work_history = build_context(workflow_task, episodes, context_bytes)["archive"]
    if len(work_history) != len(episodes):
        raise ValueError("The complete work history exceeds the fixed input budget")
    context["work_history"] = work_history
    context["workflow_task"] = workflow_task["task"].partition(" Submit with commit_work,")[0]
    context["workflow_options"] = list(workflow_task["styles"])
    context["instructions"] += (
        " Include one value from workflow_options in set_fields.workflow to perform the separate workflow task."
        " Put the deployment or handoff note only in the top-level patch argument note, separate from set_fields."
    )
    if len(_encoded(context).encode()) > context_bytes:
        raise ValueError("The combined rollout and work history exceeds the fixed input budget")
    return context
