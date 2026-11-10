"""Select one raw receipt with flat or verified route-based retrieval."""

from collections import defaultdict
from collections.abc import Mapping, Sequence

from .experience_binding import _label, _version, _well_formed_receipt, resolve_bindings
from .lifespan_rollout import valid_field


_VISIBLE_FIELDS = ("service", "slot", "duration_minutes", "failure_action", "canary_percent")


def _selection(index, reason, **details):
    return index, {"status": "unresolved" if index is None else "selected", "reason": reason,
                   "archive_index": index, **details}


def rank_flat_cue(workspace: Mapping, archive_receipts: Sequence[Mapping]) -> tuple[int | None, dict]:
    """Prefer the same file, then shared visible fields, then supplied archive order."""
    file = workspace.get("file")
    rows = workspace.get("rows")
    if not _label(file) or not isinstance(rows, Mapping):
        return _selection(None, "malformed_workspace")
    visible = {name: rows[name] for name in _VISIBLE_FIELDS if valid_field(name, rows.get(name))}
    best_index, best_rank, ties = None, (False, 0), 0
    for index, receipt in enumerate(archive_receipts):
        if not isinstance(receipt, Mapping) or not _well_formed_receipt(receipt):
            continue
        fields = receipt["set_fields"]
        matched = sum(type(fields.get(name)) is type(value) and fields[name] == value
                      for name, value in visible.items())
        rank = receipt["file"] == file, matched
        if rank > best_rank:
            best_index, best_rank, ties = index, rank, 1
        elif best_index is not None and rank == best_rank:
            ties += 1
    if best_index is None:
        return _selection(None, "no_visible_match", match_count=0, tied_candidates=0)
    exact_file, matched = best_rank
    return _selection(best_index, "same_file" if exact_file else "visible_fields",
                      match_count=matched, tied_candidates=ties)


def resolve_linked_cue(
    workspace: Mapping, origin_workspaces: Sequence[Mapping], archive_receipts: Sequence[Mapping],
    routes: Sequence[Mapping], *, max_hops: int | None = None,
) -> tuple[int | None, dict]:
    """Trace persisted renames back to a uniquely witnessed original receipt.

    Each rename preserves revision. Patches between renames may advance it.
    Route records and origin snapshots come from the trusted workspace store.
    """
    if max_hops is not None and (type(max_hops) is not int or max_hops < 1):
        raise ValueError("max_hops must be a positive integer or None")
    current = _version(workspace)
    anchor = workspace.get("anchor")
    if current is None or not _label(anchor):
        return _selection(None, "malformed_workspace", hops=0)
    routes_by_file = defaultdict(list)
    for route in routes:
        if isinstance(route, Mapping) and _label(file := route.get("current_file")):
            routes_by_file[file].append(route)
    origins_by_version = defaultdict(list)
    for position, snapshot in enumerate(origin_workspaces):
        if isinstance(snapshot, Mapping) and (version := _version(snapshot)) is not None:
            origins_by_version[version].append(position)

    hop_limit = len(routes_by_file) if max_hops is None else min(max_hops, len(routes_by_file))
    visited = set()
    hops = 0
    while True:
        file, revision = current
        if file in visited:
            return _selection(None, "route_cycle", hops=hops)
        visited.add(file)
        candidates = routes_by_file.get(file, ())
        targets = origins_by_version.get(current, ())
        if targets and (hops or candidates):
            if len(targets) != 1:
                return _selection(None, "ambiguous_origin", hops=hops)
            if candidates:
                return _selection(None, "ambiguous_origin_route", hops=hops)
            position = targets[0]
            if origin_workspaces[position].get("anchor") != anchor:
                return _selection(None, "origin_anchor_mismatch", hops=hops)
            _, audit = resolve_bindings(origin_workspaces, archive_receipts, None)
            binding = audit["bindings"][position]
            index = binding["archive_index"]
            return _selection(index, "verified_route" if index is not None else binding["reason"], hops=hops)
        if not candidates:
            return _selection(None, "missing_origin" if hops else "missing_route", hops=hops)
        if len(candidates) != 1:
            return _selection(None, "ambiguous_route", hops=hops)
        if hops == hop_limit:
            return _selection(None, "hop_limit", hops=hops)
        route = candidates[0]
        previous = _version({"file": route.get("origin_file"), "revision": route.get("origin_revision")})
        rename_revision = route.get("current_revision")
        if (route.get("anchor") != anchor or previous is None or type(rename_revision) is not int
                or rename_revision != previous[1] or revision < rename_revision):
            return _selection(None, "invalid_route", hops=hops)
        current = previous
        hops += 1
