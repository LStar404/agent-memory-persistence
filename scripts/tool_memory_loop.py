import json


def _field(record, key):
    return record.get(key) if isinstance(record, dict) else getattr(record, key, None)


def run_loop(model, store, current, history, tokens, max_steps, cap=4096, log=None):
    hist = list(history or [])
    state = {"answer": None, "recall_called": False, "commit_called": False,
             "recall_hit": False, "steps": 0, "budget_failed": False}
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
                    log(step, decision, [])
                state["answer"] = str(decision.get("answer", ""))
                return state
            if kind != "tool":
                raise ValueError("bad decision kind: %r" % (kind,))
            tool = decision.get("tool")
            args = decision.get("arguments") or {}
            if tool == "recall":
                state["recall_called"] = True
                query = str(args.get("query", "")).lower().strip()
                hits = []
                if query:
                    for record in store.records():
                        text = str(_field(record, "text") or "")
                        if query in text.lower():
                            hits.append({"id": _field(record, "id"), "text": text[:200]})
                            if len(hits) >= 5:
                                break
                state["recall_hit"] = state["recall_hit"] or bool(hits)
                result, ids = hits, [hit["id"] for hit in hits]
            elif tool == "commit":
                state["commit_called"] = True
                note_id = "note-%d" % step
                store.put_evidence(note_id, str(args.get("text", "")), "self", "note", "commit")
                result, ids = {"ok": True, "id": note_id}, [note_id]
            else:
                raise ValueError("unknown tool: %r" % (tool,))
            if log:
                log(step, decision, ids)
            hist.append({"role": "tool",
                         "text": json.dumps({"tool": tool, "result": result}, ensure_ascii=False)})
        state["exhausted"] = True
        return state
    except Exception as exc:  # noqa: BLE001
        state.update(answer=None, error="%s: %s" % (type(exc).__name__, exc))
        return state
