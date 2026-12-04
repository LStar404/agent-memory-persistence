import json
import re

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7a3]")
_ASCII_WORD_RE = re.compile(r"[^a-z0-9]+")
_PROVENANCE_PREFIX = "（别人说的，不是你自己的记录）"
_TAG_PREFIX = "[来源: %s] "
PROVENANCE_STYLES = ("sentence", "tag")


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
    scored = []
    for record in records:
        text = str(_field(record, "text") or "")
        scored.append((len(query_tokens & _tokenize(text)), record, text))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored


def _provenance_prefix(source, style):
    if style == "tag":
        return _TAG_PREFIX % (source if source is not None else "unknown")
    return _PROVENANCE_PREFIX


def run_loop(model, store, current, history, tokens, max_steps, cap=4096, log=None,
             strip_provenance=False, enforce_provenance=False, provenance_style="sentence",
             gate_non_self=False):
    if provenance_style not in PROVENANCE_STYLES:
        raise ValueError("bad provenance_style: %r" % (provenance_style,))
    hist = list(history or [])
    state = {"answer": None, "recall_called": False, "commit_called": False,
             "recall_hit": False, "recall_exact": False, "steps": 0, "budget_failed": False}
    try:
        for step in range(1, max_steps + 1):
            state["steps"] = step
            context = {
                "instructions": "请自然、简短地回应，把回复写在 answer 中。你可以使用工具。",
                "tools": [{"name": "recall", "description": "按关键词检索你自己的记忆记录，参数 query"},
                          {"name": "commit", "description": "写一条记录到你的记忆，参数 text"}],
                "history": hist, "current": current,
            }
            size = len(json.dumps(context, ensure_ascii=False).encode("utf-8"))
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
                result, ids = hits, [hit["id"] for hit in hits]
                ranked = [{"id": _field(record, "id"), "score": score}
                          for score, record, _ in scored[:6]]
                info = {"query": query, "scores": top_scores, "ranked": ranked}
            elif tool == "commit":
                state["commit_called"] = True
                note_id = "note-%d" % step
                store.put_evidence(note_id, str(args.get("text", "")), "self", "note", "commit")
                result, ids = {"ok": True, "id": note_id}, [note_id]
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
