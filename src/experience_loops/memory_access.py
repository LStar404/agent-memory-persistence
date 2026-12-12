"""Shared read policies for the durable loop and the controlled memory experiments."""

from .memory import MemoryStore


STRATEGIES = ("retrieval", "reread", "dependency", "state")
EXPERIMENTAL_STRATEGIES = (
    "state_plus", "state_evidence", "state_filler", "state_evidence_mismatch", "indexed",
)
STATE_STRATEGIES = frozenset(("state", "state_plus", "state_evidence", "state_filler",
                              "state_evidence_mismatch"))


def evidence_directory(store: MemoryStore, *, subject=None, dimension=None, self_only=False):
    """Six recent pointers, newest first. Directory lookup never loads evidence text."""
    window = store.read_window(subject=subject, dimension=dimension, self_only=self_only,
                               kind="evidence", limit=6, metadata_only=True)
    window["records"].reverse()
    return window


def recall_window(store: MemoryStore, arguments, *, strategy, subject=None, dimension=None):
    """A model filter can narrow the host's view, never replace its constraints."""
    kind = arguments.get("kind")
    if strategy != "dependency":
        if kind not in (None, "evidence"):
            return {"revision": store.revision, "records": [], "omitted_records": 0}
        kind = "evidence"
    for field, scope in (("subject", subject), ("dimension", dimension)):
        if scope is not None and arguments.get(field) not in (None, scope):
            return {"revision": store.revision, "records": [], "omitted_records": 0}
    return store.read_window(
        subject=subject or arguments.get("subject"), dimension=dimension or arguments.get("dimension"),
        kind=kind, record_id=arguments.get("id"),
        limit=arguments.get("limit", 3 if strategy == "indexed" else None),
        active_only=strategy != "retrieval",
    )


def trim_recall(result, keep, *, newest):
    """Preserve whole records and count both query and display omissions."""
    records = result["records"]
    kept = (records[-keep:] if newest and keep else records[:keep])
    return {**result, "records": kept,
            "omitted_records": result.get("omitted_records", 0) + len(records) - len(kept)}
