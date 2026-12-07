import json
import re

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


def _drop_lowest_item(hist_list):
    """Drop the last (lowest scored) record from the largest recall result.

    Returns the number of characters removed, or 0 when nothing can be dropped.
    """
    best = None
    for message in hist_list:
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        try:
            payload = json.loads(str(message.get("text") or ""))
        except ValueError:
            continue
        result = payload.get("result")
        if isinstance(result, list) and len(result) > 1:
            size = sum(len(str(item.get("text") or "")) for item in result)
            if best is None or size > best[0]:
                best = (size, message, payload, result)
    if best is None:
        return 0
    _, message, payload, result = best
    dropped = result.pop()
    payload["truncated"] = True
    message["text"] = json.dumps(payload, ensure_ascii=False)
    return len(str(dropped.get("text") or ""))


def run_loop(model, store, current, history, tokens, max_steps, cap=4096, log=None,
             strip_provenance=False, enforce_provenance=False, provenance_style="sentence",
             gate_non_self=False, budget_policy="fail", truncation_notice=False,
             state_mode="off", plan_field=False):
    if provenance_style not in PROVENANCE_STYLES:
        raise ValueError("bad provenance_style: %r" % (provenance_style,))
    if budget_policy not in BUDGET_POLICIES:
        raise ValueError("bad budget_policy: %r" % (budget_policy,))
    hist = list(history or [])
    current_ctx = current
    trimmed_history = 0
    trimmed_current_chars = 0
    state = {"answer": None, "recall_called": False, "commit_called": False,
             "recall_hit": False, "recall_exact": False, "recent_called": False,
             "retract_called": False, "retract_ok": False, "retract_error": None,
             "retract_target": None,
             "steps": 0, "budget_failed": False,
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
            size = _context_bytes(context)
            if size > cap:
                if budget_policy == "trim_memory":
                    if truncation_notice and not any(
                            isinstance(m, dict) and m.get("notice") for m in hist):
                        hist.append({"role": "tool", "notice": True,
                                     "text": json.dumps({"truncated": True,
                                                         "notice": TRUNCATION_NOTICE},
                                                        ensure_ascii=False)})
                        context["history"] = hist
                        size = _context_bytes(context)
                    while size > cap:
                        removed = _drop_lowest_item(hist)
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
            if isinstance(raw, str):
                raw = json.loads(raw)
            decision = (raw or {}).get("decision") or {}
            kind = decision.get("kind")
            if kind == "final":
                if log:
                    log(step, decision, [], {})
                state["answer"] = str(decision.get("answer", ""))
                return state
            if kind != "tool":
                raise ValueError("bad decision kind: %r" % (kind,))
            tool = decision.get("tool")
            args = decision.get("arguments") or {}
            info = {}
            if tool == "recall":
                state["recall_called"] = True
                query = str(args.get("query", ""))
                all_records = list(store.records())
                if gate_non_self:
                    all_records = [record for record in all_records
                                   if _field(record, "source") in (None, "self")]
                scored = _score_records(all_records, _tokenize(query))
                top = scored[:5]
                top_scores = [item[0] for item in top]
                best = top_scores[0] if top_scores else 0
                selected = all_records[-3:] if best == 0 else [record for _, record, _ in top]
                texts = {id(record): text for _, record, text in top}
                hits = []
                for record in selected:
                    text = texts.get(id(record), str(_field(record, "text") or ""))[:200]
                    source = _field(record, "source")
                    item = {"id": _field(record, "id"), "text": text}
                    if not strip_provenance:
                        item["provenance"] = source
                    if enforce_provenance:
                        if source is not None and source != "self":
                            item["text"] = _provenance_prefix(source, provenance_style) + item["text"]
                        item["citable"] = (source is None or source == "self")
                    hits.append(item)
                state["recall_hit"] = state["recall_hit"] or bool(hits)
                state["recall_exact"] = state["recall_exact"] or (best > 0)
                if hits:
                    recall_state = "found"
                elif gate_non_self:
                    recall_state = "gated" if any(
                        _field(record, "source") not in (None, "self")
                        for record in store.records()) else "empty"
                else:
                    recall_state = "empty"
                state["recall_state"] = recall_state
                if state_mode == "sentence" and STATE_NOTICES.get(recall_state):
                    for hit in hits:
                        hit["text"] = STATE_NOTICES[recall_state] + hit["text"]
                    notice = STATE_NOTICES[recall_state]
                else:
                    notice = None
                result, ids = hits, [hit["id"] for hit in hits]
                if state_mode == "field":
                    result = {"state": recall_state, "records": hits}
                elif notice and not hits:
                    result = {"state": recall_state, "notice": notice, "records": hits}
                ranked = [{"id": _field(record, "id"), "score": score}
                          for score, record, _ in scored[:6]]
                info = {"query": query, "scores": top_scores, "ranked": ranked}
            elif tool == "recall_recent":
                state["recent_called"] = True
                all_records = list(store.records())
                if gate_non_self:
                    all_records = [record for record in all_records
                                   if _field(record, "source") in (None, "self")]
                recent = all_records[-3:]
                hits = []
                for record in recent:
                    text = str(_field(record, "text") or "")
                    item = {"id": _field(record, "id"), "text": text[:200]}
                    if plan_field and "下次想接着做：" in text:
                        item["plan"] = text.split("下次想接着做：", 1)[1].strip()[:120]
                    hits.append(item)
                state["recall_hit"] = state["recall_hit"] or bool(hits)
                state["recall_state"] = "found" if hits else "empty"
                result, ids = hits, [hit["id"] for hit in hits]
                info = {"query": "(recent)", "scores": []}
            elif tool == "commit":
                state["commit_called"] = True
                note_id = "note-%d" % step
                store.put_evidence(note_id, str(args.get("text", "")), "self", "note", "commit")
                result, ids = {"ok": True, "id": note_id}, [note_id]
            elif tool == "retract":
                state["retract_called"] = True
                target = str(args.get("id") or "").strip()
                if not target:
                    state["retract_error"] = "missing id"
                    result, ids = {"ok": False, "reason": "missing id"}, []
                else:
                    all_records = list(store.records())
                    existing_ids = {_field(record, "id") for record in all_records}
                    if target not in existing_ids:
                        state["retract_error"] = "unknown id"
                        result, ids = {"ok": False, "reason": "unknown id"}, []
                    else:
                        replacement_text = str(args.get("text") or "").strip() or "（已撤回）"
                        correction_id = "correction-%d" % step
                        store.put_evidence(correction_id, replacement_text, "self", "note", "commit")
                        state["retract_ok"] = True
                        state["retract_target"] = target
                        result, ids = {"ok": True, "id": target, "correction": correction_id}, [target, correction_id]
            else:
                raise ValueError("unknown tool: %r" % (tool,))
            if log:
                log(step, decision, ids, info)
            hist.append({"role": "tool",
                         "text": json.dumps({"tool": tool, "result": result}, ensure_ascii=False)})
        state["exhausted"] = True
        return state
    except Exception as exc:  # noqa: BLE001
        state.update(answer=None, error="%s: %s" % (type(exc).__name__, exc))
        return state
