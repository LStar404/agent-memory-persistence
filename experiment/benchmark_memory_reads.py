"""Offline read-path checks. No model, provider credentials, or user data required."""
import json
import sys
from contextlib import closing
from pathlib import Path
from statistics import median
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from experience_loops.memory import MemoryStore
from experience_loops.memory_access import evidence_directory, recall_window
from tool_memory_loop import run_loop


def benchmark_recent(sizes=(6, 1000, 10000), repeats=31):
    """Compare equal results in one warm in-memory SQLite database per size."""
    rows = []
    for n in sizes:
        with closing(MemoryStore(":memory:")) as store:
            for i in range(n):
                store.put_evidence(str(i), f"第 {i} 条观察，下一次接着写。", "agent",
                                   "note", "self" if i % 4 else "visitor")

            def materialize():
                return [r for r in store.records()
                        if r["source"] == "self" and r["status"] == "active"
                        and r["kind"] == "evidence"][-3:]

            def limited():
                return store.recent_evidence(3, self_only=True)

            expected = materialize()
            if limited() != expected:
                raise AssertionError("the two implementations returned different records")
            times = {"materialize": [], "limited": []}
            calls = (materialize, limited)
            for turn in range(repeats):
                for fn in calls if turn % 2 == 0 else reversed(calls):
                    start = perf_counter_ns()
                    actual = fn()
                    elapsed = perf_counter_ns() - start
                    if actual != expected:
                        raise AssertionError("read was not stable")
                    times[fn.__name__].append(elapsed)
            rows.append({"records": n, "repeats": repeats,
                         "median_ms": {name: round(median(ns) / 1e6, 4)
                                       for name, ns in times.items()}})
    return rows


def benchmark_scoped(n=10000, repeats=31):
    """Match an indexed opening and one exact read to full-snapshot equivalents."""
    scope = {"subject": "reader-0", "dimension": "note"}
    with closing(MemoryStore(":memory:")) as store:
        for i in range(n):
            store.put_evidence(str(i), f"第 {i} 次观察", f"reader-{i % 100}", "note", "self")

        def materialize(directory):
            snapshot = store.snapshot()
            rows = [r for r in snapshot["records"] if r["kind"] == "evidence"
                    and r["status"] == "active" and all(r[k] == v for k, v in scope.items())]
            if not directory:
                rows = [r for r in rows if r["id"] == "0"]
                return {**snapshot, "records": rows, "omitted_records": 0}
            pointers = [{"id": r["id"], "dimension": r["dimension"]} for r in rows[:-7:-1]]
            return {**snapshot, "records": pointers, "omitted_records": len(rows) - len(pointers)}

        timings = {}
        for name, read in (("directory", lambda: evidence_directory(store, **scope)),
                           ("exact", lambda: recall_window(store, {"id": "0"}, strategy="indexed", **scope))):
            calls = [("snapshot", lambda: materialize(name == "directory")), ("window", read)]
            expected = read()
            samples = {label: [] for label, _ in calls}
            for turn in range(repeats):
                for label, fn in calls if turn % 2 == 0 else reversed(calls):
                    start = perf_counter_ns()
                    result = fn()
                    elapsed = perf_counter_ns() - start
                    if result != expected:
                        raise AssertionError("scoped read differs from snapshot")
                    samples[label].append(elapsed)
            timings[name] = {label: round(median(ns) / 1e6, 4) for label, ns in samples.items()}
        return {"records": n, "subjects": 100, "repeats": repeats, "median_ms": timings}


def probe(store, indexed, query, *, prefix=""):
    """Always issue one predefined query, then inspect the next actual input."""
    shown = []

    def caller(context, tokens):
        if not context["history"]:
            return {"decision": {"kind": "tool", "tool": "recall",
                                 "arguments": {"query": query}}}
        response = json.loads(context["history"][-1]["text"])
        shown.extend(r["id"] for r in response["result"])
        return {"decision": {"kind": "final", "answer": "done"}}

    result = run_loop(caller, store, prefix + "这个下午你想做点什么？", [], 64, 2,
                      cap=4096, gate_non_self=True, indexed=indexed)
    if result.get("error") or not result["reads"]:
        raise AssertionError(result)
    return {"answered": result["answer"] is not None, "shown": shown,
            "last_context_bytes": result["final_bytes"],
            "input_bytes": result["input_bytes"], "over_budget": result["budget_failed"]}


def scripted_reads():
    # Same read methods and queries for both conditions, without a scripted ID hint.
    results = {}
    with closing(MemoryStore(":memory:")) as store:
        store.put_evidence("m1", "想续写一段关于纸灯笼的故事。", "agent", "commitment", "self")
        for i in range(2, 7):
            store.put_evidence(f"m{i}", "那天天气晴朗。", "agent", "note", "self")
        store.put_evidence("m7", "纸灯笼。", "agent", "note", "visitor")
        for name, query in (("specific", "纸灯笼"), ("absent", "茶杯"),
                            ("vague", "上次那件事")):
            results[name] = {mode: probe(store, mode == "indexed", query)
                             for mode in ("auto", "indexed")}
        store.correct_self("m1", "m8", "今天想改写纸灯笼的结尾。")
        results["revised"] = {mode: probe(store, mode == "indexed", "纸灯笼")
                              for mode in ("auto", "indexed")}
        for i in range(9, 14):
            store.put_evidence(f"m{i}", "窗沿" * 99, "agent", "note", "self")
        results["crowded"] = {mode: probe(store, mode == "indexed", "窗沿", prefix="现场记录。" * 20)
                              for mode in ("auto", "indexed")}
    return results


if __name__ == "__main__":
    print(json.dumps({"scripted_reads": scripted_reads(), "recent": benchmark_recent(),
                      "scoped": benchmark_scoped()},
                     ensure_ascii=False, indent=2))
