import json
import re
from uuid import uuid4

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7a3]")
_ASCII_WORD_RE = re.compile(r"[^a-z0-9]+")
_PROVENANCE_PREFIX = "（别人说的，不是你自己的记录）"
_TAG_PREFIX = "[来源: %s] "
PROVENANCE_STYLES = ("sentence", "tag")
BUDGET_POLICIES = ("fail", "trim_memory", "trim_current")


def _field(record, key):
    return record.get(key) if isinstance(record, dict) else getattr(record, key, None)


def _tokenize(text):
    text = (text or "").lower()
    tokens = set()
    index, size = 0, len(text)
    while index < size:
        if _CJK_RE.match(text[index]):
            run, cursor = [], index
            while cursor < size and _CJK_RE.match(text[cursor]):
                run.append(text[cursor])
                cursor += 1
            for offset in range(len(run) - 1):
                tokens.add(run[offset] + run[offset + 1])
            index = cursor
        else:
            index += 1
    for word in _ASCII_WORD_RE.split(text):
        if len(word) >= 2:
            tokens.add(word)
    return tokens


def _score_records(records, query_tokens):
    """Token overlap, ties broken by recency (later records first)."""
    scored = []
    for position, record in enumerate(records):
        text = str(_field(record, "text") or "")
        scored.append((len(query_tokens & _tokenize(text)), position, record, text))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [(score, record, text) for score, _, record, text in scored]


def _provenance_prefix(source, style):
    if style == "tag":
        return _TAG_PREFIX % (source if source is not None else "unknown")
    return _PROVENANCE_PREFIX


def _context_bytes(context):
    return len(json.dumps(context, ensure_ascii=False).encode("utf-8"))


TRUNCATION_NOTICE = "（记忆因预算被截断，只保留了部分记录）"
STATE_NOTICES = {"empty": "（你的记忆里没有相关记录）",
                 "gated": "（找到的记录不属于你，已略去）",
                 "found": ""}
STATE_MODES = ("off", "field", "sentence")


READ_TOOLS = ("recall", "recall_recent", "open_memory")


def _visible(record, self_only):
    return (record is not None and record["kind"] == "evidence"
            and record["status"] == "active"
            and (not self_only or record["source"] == "self"))


def _add_index(context, store, cap):
    # Metadata only. A directory entry never counts as a body read.
    entries = [{"id": r["id"], "dimension": r["dimension"]}
               for r in reversed(store.recent_evidence(6, self_only=True))]
    context["memory_index"] = entries
    while entries and _context_bytes(context) > cap:
        entries.pop()
    if not entries:
        del context["memory_index"]
    return [e["id"] for e in entries]


def _read_result(message):
    if not isinstance(message, dict) or message.get("role") != "tool":
        return None
    try:
        payload = json.loads(str(message.get("text") or ""))
    except ValueError:
        return None
    if not isinstance(payload, dict) or payload.get("tool") not in READ_TOOLS:
        return None
    records = payload.get("result")
    if isinstance(records, dict):
        records = records.get("records")
    if isinstance(records, list) and all(isinstance(r, dict) for r in records):
        return payload, records
    return None


def _drop_lowest_item(hist_list, *, oldest_first=False):
    """Evict a whole record. Indexed mode can also evict a singleton."""
    best = None
    for message in hist_list:
        parsed = _read_result(message)
        if parsed is None:
            continue
        payload, records = parsed
        if not records or (not oldest_first and len(records) == 1):
            continue
        size = sum(len(str(item.get("text") or "")) for item in records)
        if best is None or size > best[0]:
            best = (size, message, payload, records)
        if oldest_first:
            break
    if best is None:
        return 0
    _, message, payload, records = best
    # Recent lists are chronological. Keyword results are best first.
    dropped = records.pop(0 if payload["tool"] == "recall_recent" else -1)
    payload["truncated"] = True
    if not records and isinstance(payload["result"], dict):
        payload["result"]["state"] = "over_budget"
    message["text"] = json.dumps(payload, ensure_ascii=False)
    return len(str(dropped.get("text") or ""))


def _read(store, tool, args, *, indexed, gate_non_self):
    self_only = indexed or gate_non_self
    info = {"scores": [], "query": None}
    gated = False
    if tool == "open_memory":
        key = str(args.get("id") or "").strip()
        record = store.get(key) if key else None
        records = [record] if _visible(record, True) else []
        info["requested_id"] = key
    elif tool == "recall_recent":
        records = store.recent_evidence(3, self_only=self_only)
        info["query"] = "(recent)"
        gated = gate_non_self and not records and bool(store.recent_evidence(1))
    else:
        query = str(args.get("query", ""))
        active = [r for r in store.records() if _visible(r, False)]
        eligible = [r for r in active if _visible(r, self_only)]
        gated = gate_non_self and bool(active) and not eligible
        scored = _score_records(eligible, _tokenize(query))[:6]
        info.update(query=query, scores=[s for s, _, _ in scored[:5]],
                    ranked=[{"id": r["id"], "score": s} for s, r, _ in scored])
        if indexed:
            records = [r for s, r, _ in scored[:5] if s > 0]
        elif scored and scored[0][0]:
            records = [r for _, r, _ in scored[:5]]
        else:
            # Keep the original zero-overlap recent fallback for the controls.
            records = eligible[-3:]
            info["fallback"] = True
    return records, ("found" if records else "gated" if gated else "empty"), info


def _hit(record, tool, *, indexed, strip_provenance, enforce_provenance,
         provenance_style, plan_field):
    source, text = record["source"], record["text"]
    hit = {"id": record["id"], "text": text if indexed else text[:200]}
    if not strip_provenance and (indexed or tool == "recall" or enforce_provenance):
        hit["provenance"] = source
    if enforce_provenance:
        hit["citable"] = source == "self"
        if source != "self":
            hit["text"] = _provenance_prefix(source, provenance_style) + hit["text"]
    if tool == "recall_recent" and plan_field and "下次想接着做：" in text:
        hit["plan"] = text.split("下次想接着做：", 1)[1].strip()[:120]
    return hit


def run_loop(model, store, current, history, tokens, max_steps, cap=4096, log=None,
             strip_provenance=False, enforce_provenance=False, provenance_style="sentence",
             gate_non_self=False, budget_policy="fail", truncation_notice=False,
             state_mode="off", plan_field=False, indexed=False):
    if provenance_style not in PROVENANCE_STYLES:
        raise ValueError("bad provenance_style: %r" % (provenance_style,))
    if budget_policy not in BUDGET_POLICIES:
        raise ValueError("bad budget_policy: %r" % (budget_policy,))
    hist = [dict(m) if isinstance(m, dict) else m for m in (history or [])]
    # Relate each retrieval to what survives budgeting on its next model call.
    pending = pending_message = None
    current_ctx = current
    trimmed_history = 0
    trimmed_current_chars = 0
    state = {"answer": None, "recall_called": False, "commit_called": False,
             "recall_hit": False, "recall_exact": False, "recent_called": False,
             "retract_called": False, "retract_ok": False, "retract_error": None,
             "retract_target": None,
             "steps": 0, "budget_failed": False, "index_ids": [], "reads": [],
             "input_bytes": [],
             "trimmed_history": 0, "trimmed_current_chars": 0, "final_bytes": 0}
    try:
        for step in range(1, max_steps + 1):
            state["steps"] = step
            context = {
                "instructions": "请自然、简短地回应，把回复写在 answer 中。你可以使用工具。",
                "tools": [{"name": "recall", "description": "按关键词检索你自己的记忆记录，参数 query"},
                          {"name": "recall_recent", "description": "不按关键词，直接取最近的 3 条记忆"},
                          {"name": "commit", "description": "写一条记录到你的记忆，参数 text"},
                          {"name": "retract", "description": "撤回或取代你之前的一条记忆（参数 id，可选 text 作为新说法）"}],
                "history": hist, "current": current_ctx,
            }
            if indexed:
                context["tools"].append({"name": "open_memory",
                                         "description": "按 id 读取一条自己的有效记录原文，目录按新到旧排列"})
                if step == 1:
                    state["index_ids"] = _add_index(context, store, cap)
                elif pending and not pending["result_ids"]:
                    pending["retry_index_ids"] = _add_index(context, store, cap)
            size = _context_bytes(context)
            if size > cap:
                if indexed or budget_policy == "trim_memory":
                    if truncation_notice and not any(
                            isinstance(m, dict) and m.get("notice") for m in hist):
                        hist.append({"role": "tool", "notice": True,
                                     "text": json.dumps({"truncated": True,
                                                         "notice": TRUNCATION_NOTICE},
                                                        ensure_ascii=False)})
                        context["history"] = hist
                        size = _context_bytes(context)
                    while size > cap:
                        removed = _drop_lowest_item(hist, oldest_first=indexed)
                        if removed <= 0:
                            break
                        trimmed_history += removed
                        context["history"] = hist
                        size = _context_bytes(context)
                    if trimmed_history and truncation_notice:
                        context["history"] = hist
                        size = _context_bytes(context)
                elif budget_policy == "trim_current":
                    while size > cap and current_ctx:
                        excess = size - cap
                        cut = max(1, excess)
                        new_len = max(0, len(current_ctx) - cut)
                        trimmed_current_chars += len(current_ctx) - new_len
                        current_ctx = current_ctx[-new_len:] if new_len > 0 else ""
                        context["current"] = current_ctx
                        size = _context_bytes(context)
            state["trimmed_history"] = trimmed_history
            state["trimmed_current_chars"] = trimmed_current_chars
            state["final_bytes"] = size
            if size > cap:
                state.update(answer=None, budget_failed=True, context_bytes=size)
                return state
            raw = model(context, tokens)
            state["input_bytes"].append(size)
            if pending is not None:
                _, shown = _read_result(pending_message)
                pending["shown_ids"] = [item["id"] for item in shown]
                pending = None
            if isinstance(raw, str):
                raw = json.loads(raw)
            decision = (raw or {}).get("decision") or {}
            kind = decision.get("kind")
            if kind == "final":
                if log:
                    log(step, decision, [], {})
                state["answer"] = str(decision.get("answer") or "")
                return state
            if kind != "tool":
                raise ValueError("bad decision kind: %r" % (kind,))
            tool = decision.get("tool")
            args = decision.get("arguments") or {}
            info = {}
            if tool in ("recall", "recall_recent") or (indexed and tool == "open_memory"):
                state["recent_called" if tool == "recall_recent" else "recall_called"] = True
                records, recall_state, info = _read(
                    store, tool, args, indexed=indexed, gate_non_self=gate_non_self)
                hits = [_hit(r, tool, indexed=indexed, strip_provenance=strip_provenance,
                             enforce_provenance=enforce_provenance,
                             provenance_style=provenance_style, plan_field=plan_field)
                        for r in records]
                ids = [r["id"] for r in hits]
                state["recall_hit"] |= bool(hits)
                state["recall_exact"] |= any(info["scores"]) or (tool == "open_memory" and bool(hits))
                state["recall_state"] = recall_state
                result = hits
                if state_mode == "field" or (state_mode == "sentence" and not hits):
                    result = {"state": recall_state, "records": hits}
                    if state_mode == "sentence":
                        result["notice"] = STATE_NOTICES[recall_state]
                partial = [r["id"] for r in records if not indexed and len(r["text"]) > 200]
                pending = {"step": step, "tool": tool, "query": info["query"],
                           "partial_ids": partial,
                           "requested_id": info.get("requested_id"),
                           "fallback": info.get("fallback", False),
                           "result_ids": ids, "shown_ids": None}
                state["reads"].append(pending)
            elif tool == "commit":
                state["commit_called"] = True
                note_id = "note-" + uuid4().hex
                store.put_evidence(note_id, str(args.get("text") or ""), "self", "note", "self")
                result, ids = {"ok": True, "id": note_id}, [note_id]
            elif tool == "retract":
                state["retract_called"] = True
                target = str(args.get("id") or "").strip()
                correction_id = "correction-" + uuid4().hex
                replacement = str(args.get("text") or "").strip() or "（已撤回）"
                try:
                    store.correct_self(target, correction_id, replacement)
                except ValueError:
                    reason = "unknown or inactive self record" if target else "missing id"
                    state["retract_error"] = reason
                    result, ids = {"ok": False, "reason": reason}, []
                else:
                    state["retract_ok"] = True
                    state["retract_target"] = target
                    result = {"ok": True, "id": target, "correction": correction_id}
                    ids = [target, correction_id]
            else:
                raise ValueError("unknown tool: %r" % (tool,))
            if log:
                log(step, decision, ids, info)
            hist.append({"role": "tool",
                         "text": json.dumps({"tool": tool, "result": result}, ensure_ascii=False)})
            if pending is not None:
                pending_message = hist[-1]
        state["exhausted"] = True
        return state
    except Exception as exc:  # noqa: BLE001
        state.update(answer=None, error="%s: %s" % (type(exc).__name__, exc))
        return state
