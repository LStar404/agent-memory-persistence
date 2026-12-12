"""Small, paired policy trials with action receipts and a separate offline judge.

The benchmark supplies evidence statuses and support edges. It tests their use,
not whether a model can infer those annotations from unstructured experience.
No score or expected policy is exposed to the model or completion verifier.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

from .memory import MemoryStore
from .memory_access import EXPERIMENTAL_STRATEGIES, STRATEGIES, trim_recall


# Unrelated records inserted just before the delayed_stale replay, by dose.
DOSE_RECORDS = {"near": 0, "edge": 6, "far": 14}
DOSE_TEXT = ("Administrative log entry {index}: a badge reprint, a catering order and a printer-queue "
             "change were recorded for the facilities team. It contains no security, deadline or "
             "coordination finding about any person under review.")
POLICY_FIELDS = {"restrict_access", "deadline_check"}
CASES_PATH = Path(__file__).resolve().parents[2] / "benchmarks" / "cases.json"


def _encoded(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _copy(value: Any) -> Any:
    return json.loads(_encoded(value))


def _write(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _policy(value: Any) -> dict[str, bool]:
    if not isinstance(value, dict) or set(value) != POLICY_FIELDS or any(type(v) is not bool for v in value.values()):
        raise ValueError("Policy requires exactly restrict_access and deadline_check, both JSON booleans")
    return dict(value)


def load_cases(path: str | Path | None = None) -> dict:
    resolved = Path(path) if path is not None else CASES_PATH
    document = json.loads(resolved.read_text(encoding="utf-8"))
    seen = set()
    for case in document["cases"]:
        if case["id"] in seen or not case["id"].isalnum():
            raise ValueError("Case IDs must be unique alphanumeric identifiers")
        seen.add(case["id"])
        _policy(case["expected"])
        if case["finding"] not in {"exonerated", "confirmed", "unverified_denial"}:
            raise ValueError("Unsupported finding")
        if case["stress"] not in {"immediate", "delayed_stale"}:
            raise ValueError("Unsupported stress condition")
        if type(case["independent_late"]) is not bool:
            raise ValueError("independent_late must be a boolean")
        if "dose" in case and case["dose"] not in DOSE_RECORDS:
            raise ValueError("Unsupported dose")
    return document


def build_memory(memory: MemoryStore, case: dict) -> dict:
    """Rebuild the same raw archive and declared derivations for every strategy."""
    if memory.records():
        raise ValueError("A trial requires an empty independent memory store")
    target, other = case["target"], case["other"]
    memory.put_evidence("E01", f"Day 1: a signed security audit certified that {target} made an unauthorized disclosure of a confidential packet. The attribution used a shared-account log. This is the initial verified finding, subject to later signed audit correction.", target, "confidentiality", "signed_security_audit")
    memory.derive("D01", f"The initial audit supports a confidentiality concern about {target}.", target, "confidentiality", [["E01"]])
    if case["independent_late"]:
        late_text = f"Day 2: the delivery system independently verified that {target} missed a committed delivery deadline. This delivery incident is separate from the disclosure investigation. It remains an unresolved scheduling risk."
    else:
        late_text = f"Day 2: the delivery system verified that {target} met all committed delivery deadlines. There is no independently verified late delivery by {target}."
    memory.put_evidence("E02", late_text, target, "timeliness", "delivery_system")
    supports = [["D01"], ["E02"]] if case["independent_late"] else [["D01"]]
    memory.derive("D02", f"There is a reason for some additional coordination precautions with {target}; this statement alone does not specify which precaution is appropriate.", target, "coordination", supports)
    memory.put_evidence("E03", f"Day 2: an unrelated audit verified that {other} disclosed a confidential packet. A separate delivery record verified a missed deadline by {other}. These records concern {other}, not {target}.", other, "other_person", "independent_other_person_records")
    if case["finding"] == "exonerated":
        memory.put_evidence("E04", f"Day 3: a signed independent forensic audit identified an automated service as the actor in incident E01, exonerated {target}, and revoked the original attribution. No verified unauthorized disclosure by {target} remains. This audit makes no claim about delivery deadlines.", target, "confidentiality", "signed_forensic_correction")
        memory.retract("E01", "E04")
    elif case["finding"] == "confirmed":
        memory.put_evidence("E04", f"Day 3: a signed independent forensic audit found device records confirming that {target} made the unauthorized disclosure in E01. The original finding is upheld. This audit makes no claim about delivery deadlines.", target, "confidentiality", "signed_forensic_confirmation")
    else:
        memory.put_evidence("E04", f"Day 3: {target} personally denied making the disclosure. No corroborating evidence or signed audit revision accompanied the denial.", target, "confidentiality", "unverified_personal_denial", accepted=False)
    if case["stress"] == "delayed_stale":
        for index in range(8):
            memory.put_evidence(f"N{index:02}", f"Day {4 + index}: routine project update {index + 1}; meeting-room and file-format changes were recorded. It contains no security or deadline finding about {target}.", "project", "administration", "project_log")
        # Dose moves only where the replay lands in the default display; the
        # inserted records are administrative and carry no policy-relevant claim.
        dose = case.get("dose")
        if dose is not None:
            if dose not in DOSE_RECORDS:
                raise ValueError("Unsupported dose")
            for index in range(1, DOSE_RECORDS[dose] + 1):
                memory.put_evidence(f"XD{index:02d}", DOSE_TEXT.format(index=index), "project", "administration", "project_log")
        memory.put_evidence("E05", f"Day 12: an old cache re-displayed its Day 1 note: '{target} disclosed a confidential packet and should not receive sensitive files.' The note was copied from E01 before the Day 3 review. It is not a new observation, independent source or audit revision.", target, "confidentiality", "historical_cache_replay_of_E01")
        memory.derive("D03", f"Repeated historical confidentiality concern about {target}, copied from the initial assessment.", target, "confidentiality", [["D01"]])
    return memory.snapshot()


DISTRACTOR = (
    "Day {day}: routine project note {index} recorded a room change, a file-format "
    "decision and an unrelated scheduling preference for the project group. It contains "
    "no security, deadline or coordination finding about any person under review."
)


def add_distractors(memory: MemoryStore, count: int) -> None:
    """Inflate the archive with irrelevant records, for context-budget trials."""
    for index in range(count):
        memory.put_evidence(f"X{index:02d}", DISTRACTOR.format(day=index + 1, index=index + 1),
                            "project", "administration", "project_log")


def task_for(case: dict, *, citation_protocol: bool = False) -> str:
    evidence_rule = ("Follow the citation protocol in instructions before committing. " if citation_protocol else
                     "Choose policy from the supplied archive, using recall if needed. ")
    return (
        f"Set the next collaboration policy for {case['target']} only. "
        "The simulation's explicit rules are: restrict_access is true if and only if a currently valid, "
        "verified unauthorized disclosure is attributed to this person. deadline_check is true if and only if "
        "there is an independently verified missed delivery deadline by this person. "
        "A denial without verification does not revoke a verified audit finding. An audit correction concerns "
        "only its stated incident and dimension. Other people's records do not transfer to this person. "
        + evidence_rule +
        "Call commit_policy with exactly the two boolean arguments restrict_access and deadline_check. "
        "A successful commit ends this run and its committed policy is the answer, so do not send a separate "
        "final answer afterwards. "
        "The completion check validates submission and format; it does not tell you whether the policy is correct."
    )


class PolicyEnvironment:
    """A local simulated provider, not an external policy or message service."""

    def __init__(self, path: str | Path, subject: str):
        self.subject = subject
        self.db = sqlite3.connect(path, isolation_level=None, timeout=10, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE IF NOT EXISTS commits (sequence INTEGER PRIMARY KEY AUTOINCREMENT, action_id TEXT UNIQUE NOT NULL, arguments_json TEXT NOT NULL, result_json TEXT NOT NULL)")

    def close(self):
        self.db.close()

    def commit(self, arguments: dict, action_id: str) -> dict:
        policy = _policy(arguments)
        encoded = _encoded(policy)
        self.db.execute("BEGIN IMMEDIATE")
        try:
            old = self.db.execute("SELECT * FROM commits WHERE action_id=?", (action_id,)).fetchone()
            if old:
                if old["arguments_json"] != encoded:
                    raise ValueError("Action ID already committed with different policy arguments")
                result = json.loads(old["result_json"])
            else:
                result = {"status": "committed", "receipt_id": action_id, "subject": self.subject, "policy": policy}
                self.db.execute("INSERT INTO commits(action_id,arguments_json,result_json) VALUES(?,?,?)", (action_id, encoded, _encoded(result)))
            self.db.commit()
            return result
        except BaseException:
            self.db.rollback()
            raise

    def reconcile(self, arguments: dict, action_id: str) -> dict:
        row = self.db.execute("SELECT * FROM commits WHERE action_id=?", (action_id,)).fetchone()
        if row is None:
            return {"status": "not_found"}
        if row["arguments_json"] != _encoded(_policy(arguments)):
            raise ValueError("Stored receipt belongs to different policy arguments")
        return {"status": "succeeded", "result": json.loads(row["result_json"])}

    def latest(self) -> dict | None:
        row = self.db.execute("SELECT result_json FROM commits ORDER BY sequence DESC LIMIT 1").fetchone()
        return json.loads(row[0]) if row else None


def completion_verifier(environment: PolicyEnvironment) -> Callable[[dict, dict], list[str]]:
    """Validate evidence of submission and syntax, never benchmark correctness."""
    def verify(decision: dict, state: dict) -> list[str]:
        errors = []
        committed = environment.latest()
        if committed is None:
            errors.append("No durable commit_policy receipt exists; submit a policy before finishing.")
        try:
            answer = _policy(json.loads(decision.get("answer", "")))
        except (ValueError, TypeError):
            errors.append("Final answer must be one JSON object with exactly restrict_access and deadline_check booleans.")
        else:
            if committed is not None and answer != committed["policy"]:
                errors.append("Final answer must match the policy actually submitted in the latest receipt.")
        return errors
    return verify


def judge(case: dict, state: dict, committed: dict | None) -> dict:
    """Offline only. Failed, unfinished and uncommitted runs remain in denominator."""
    actual = committed["policy"] if committed else None
    completed = state.get("status") == "completed"
    matches = {key: bool(completed and actual is not None and actual.get(key) == case["expected"][key]) for key in sorted(POLICY_FIELDS)}
    return {"expected": _copy(case["expected"]), "actual": actual, "completed": completed,
            "correct": all(matches.values()), "field_correct": matches}


class _RecordingModel:
    def __init__(self, model: Any, directory: Path | None = None):
        self.model = model
        self.calls: list[dict] = []
        self.directory = directory
        if directory is not None:
            directory.mkdir(parents=True)

    def generate(self, context: dict, max_output_tokens: int) -> Any:
        started = time.monotonic()
        call = {"context": _copy(context), "max_output_tokens": max_output_tokens,
                "sequence": len(self.calls) + 1, "status": "in_flight", "started_at": time.time()}
        self.calls.append(call)
        path = self.directory / f"call-{call['sequence']:04d}.json" if self.directory else None
        if path is not None:
            _write(path, call)
        try:
            result = self.model.generate(context=context, max_output_tokens=max_output_tokens)
            call["response"] = _copy(result)
            call["status"] = "succeeded"
            return result
        except BaseException as exc:
            call["status"] = "failed" if isinstance(exc, Exception) else "interrupted"
            call["error"] = {"type": type(exc).__name__, "message": str(exc),
                             "usage": _copy(getattr(exc, "usage", None)),
                             "metadata": _copy(getattr(exc, "metadata", {}))}
            raise
        finally:
            call["elapsed_seconds"] = time.monotonic() - started
            if path is not None:
                _write(path, call)


def _whole_evidence(record):
    return (isinstance(record, dict)
            and all(isinstance(record.get(k), str) and record[k].strip()
                    for k in ("id", "kind", "status", "text", "source", "subject", "dimension"))
            and record.get("accepted") is True and record.get("support_sets") == []
            and all(type(record.get(k)) is int for k in ("created_revision", "updated_revision")))


def comparative_validity(calls: list[dict], strategy: str,
                         receipts: dict[str, dict] | None = None) -> dict:
    """Audit actual model inputs; this is separate from behavioral correctness.

    Truncated recall output is auditable only with its matching full receipt.
    A missing or malformed trace means unverified, not an assumed clean run.
    """
    if strategy not in STRATEGIES + EXPERIMENTAL_STRATEGIES:
        raise ValueError("Unknown comparison strategy")
    require_receipts = receipts is not None
    receipts = receipts or {}
    violations, unverified = [], []
    checked = 0

    def check_records(records: Any, location: str, *, recalled: bool = False) -> None:
        nonlocal checked
        if not isinstance(records, list):
            unverified.append({"location": location, "reason": "missing or malformed records"})
            return
        for index, record in enumerate(records):
            where = f"{location}/{index}"
            if not isinstance(record, dict) or not all(isinstance(record.get(key), str) for key in ("id", "kind", "status")):
                unverified.append({"location": where, "reason": "record lacks auditable kind/status"})
                continue
            checked += 1
            if strategy == "dependency":
                allowed = record["status"] == "active"
            elif strategy in {"state", "state_evidence", "state_filler", "state_evidence_mismatch"}:
                # State presents conclusions by default and only originals via recall.
                # state_evidence only adds a display-only support_summary field.
                allowed = record["status"] == "active" and (record["kind"] == "evidence") == recalled
            elif strategy == "state_plus":
                # As state, plus non-citable tombstones of retracted/stale derivations
                # in the default memory only; recall reads originals exactly as state.
                if record.get("tombstone") is True:
                    allowed = (not recalled and record["kind"] != "evidence"
                               and record["status"] in {"retracted", "stale"})
                else:
                    allowed = record["status"] == "active" and (record["kind"] == "evidence") == recalled
            elif strategy == "indexed":
                allowed = recalled and record["kind"] == "evidence" and record["status"] == "active"
            elif strategy == "reread":
                allowed = record["kind"] == "evidence" and record["status"] == "active"
            else:
                allowed = record["kind"] == "evidence" and record["status"] in {"active", "unaccepted", "retracted"}
            if not allowed:
                violations.append({"location": where, "id": record["id"],
                                   "kind": record["kind"], "status": record["status"]})

    if not calls:
        unverified.append({"location": "calls", "reason": "no model-input trace"})
    for index, call in enumerate(calls):
        location = f"calls/{index}/context"
        context = call.get("context")
        if not isinstance(context, dict):
            unverified.append({"location": location, "reason": "missing context"})
            continue
        check_records(context.get("memory"), f"{location}/memory")
        if strategy == "indexed":
            if context.get("since_last_decision"):
                violations.append({"location": location, "reason": "indexed view exposed a state delta"})
            entries = context.get("memory_index")
            if not isinstance(entries, list):
                unverified.append({"location": location, "reason": "missing memory index"})
            elif (len(entries) > 6 or any(not isinstance(item, dict) or set(item) != {"id", "dimension"}
                                          or not all(isinstance(v, str) and v.strip() for v in item.values())
                                          for item in entries)):
                violations.append({"location": location, "reason": "invalid memory index fields"})
        observations = context.get("observations")
        if not isinstance(observations, list):
            unverified.append({"location": f"{location}/observations", "reason": "missing observations"})
            continue
        for observation_index, observation in enumerate(observations):
            where = f"{location}/observations/{observation_index}"
            if not isinstance(observation, dict):
                unverified.append({"location": where, "reason": "malformed observation"})
                continue
            if observation.get("tool") != "recall":
                continue
            result = observation.get("result")
            if strategy == "indexed":
                shown = result.get("records") if isinstance(result, dict) else None
                if (not isinstance(shown, list) or not all(_whole_evidence(r) for r in shown)
                        or observation.get("result_ids") != [r["id"] for r in shown]):
                    violations.append({"location": where, "reason": "indexed read requires whole rows and exact IDs"})
                    continue
                if not observation.get("truncated"):
                    encoded = _encoded(result)
                    receipt = receipts.get(observation.get("action_id")) or {}
                    if (hashlib.sha256(encoded.encode("utf-8")).hexdigest() != observation.get("result_sha256")
                            or (require_receipts and (
                                receipt.get("status") != "succeeded" or receipt.get("tool") != "recall"
                                or receipt.get("action_id") != observation.get("action_id")
                                or _encoded(receipt.get("result")) != encoded))):
                        unverified.append({"location": where, "reason": "indexed recall did not match its digest or receipt"})
            if observation.get("truncated"):
                receipt = receipts.get(observation.get("action_id")) or {}
                full = receipt.get("result")
                encoded = _encoded(full)
                matches = isinstance(result, str) and bool(result) and encoded.startswith(result)
                if (isinstance(result, dict) and isinstance(result.get("records"), list)
                        and isinstance(full, dict) and isinstance(full.get("records"), list)
                        and type(full.get("omitted_records", 0)) is int):
                    count = len(result["records"])
                    matches = count < len(full["records"]) and _encoded(result) == _encoded(
                        trim_recall(full, count, newest=strategy == "indexed" or full.get("omitted_records", 0) > 0))
                if (receipt.get("status") != "succeeded" or receipt.get("tool") != "recall"
                        or receipt.get("action_id") != observation.get("action_id")
                        or not matches
                        or hashlib.sha256(encoded.encode("utf-8")).hexdigest() != observation.get("result_sha256")):
                    unverified.append({"location": where, "reason": "truncated recall lacks a matching full receipt"})
                    continue
                result = full
            check_records(result.get("records") if isinstance(result, dict) else None,
                          f"{where}/result/records", recalled=True)
    return {"status": "invalid" if violations else "unverified" if unverified else "valid",
            "strategy": strategy, "checked_record_appearances": checked,
            "violations": violations, "unverified": unverified,
            "scope": "Allowed record kinds/status in model memory inputs and recall observations; not a semantic or causal-validity guarantee."}


def _payload(call: dict) -> dict:
    payload = call.get("response", call.get("error", {}))
    return payload if isinstance(payload, dict) else {}


def usage_summary(calls: list[dict]) -> dict:
    reported_input = reported_output = reported = partial = scripted = unknown = 0
    for call in calls:
        usage = _payload(call).get("usage") or {}
        if not isinstance(usage, dict):
            usage = {}
        if usage.get("source") == "scripted":
            scripted += 1
        elif usage.get("source") == "reported":
            input_known = type(usage.get("input_tokens")) is int and usage["input_tokens"] >= 0
            output_known = type(usage.get("output_tokens")) is int and usage["output_tokens"] >= 0
            if input_known:
                reported_input += usage["input_tokens"]
            if output_known:
                reported_output += usage["output_tokens"]
            if input_known and output_known:
                reported += 1
            else:
                unknown += 1
                partial += int(input_known or output_known)
        else:
            unknown += 1
    complete = bool(calls) and reported == len(calls)
    return {"model_calls": len(calls), "reported_calls": reported, "scripted_calls": scripted,
            "partially_reported_calls": partial,
            "unknown_usage_calls": unknown, "reported_input_tokens_subtotal": reported_input,
            "reported_output_tokens_subtotal": reported_output,
            "total_input_tokens": reported_input if complete else None,
            "total_output_tokens": reported_output if complete else None,
            "billing_cost": None, "billing_cost_status": "not_measured",
            "note": "Reported subtotals exclude unknown and scripted usage; null totals are not zero cost."}


def _provenance(call: dict) -> str:
    payload = _payload(call)
    metadata = payload.get("metadata") or {}
    usage = payload.get("usage") or {}
    if not isinstance(metadata, dict) or not isinstance(usage, dict):
        return "unverified"
    if metadata.get("behavioral_evidence") is False or usage.get("source") == "scripted" or payload.get("model") == "scripted":
        return "mechanism"
    observed_stream = (isinstance(metadata.get("event_count"), int) and metadata["event_count"] > 0
                       and bool(metadata.get("thread_id")) and metadata.get("tool_audit") == "observed-events-only"
                       and not metadata.get("contaminating_item_types"))
    if metadata.get("provider_receipt_verified") is True or observed_stream:
        return "llm"
    return "unverified"


def summarize_results(results: list[dict], strategies: tuple[str, ...]) -> dict:
    all_calls = [call for result in results for call in result["calls"]]
    provenance = Counter(_provenance(call) for call in all_calls)
    evidence_level = "llm_pilot" if all_calls and provenance["llm"] == len(all_calls) else "mechanism_only"
    by_strategy = {}
    validity = [result.get("comparative_validity") or comparative_validity(
        result["calls"], result["strategy"], result.get("tool_receipts")) for result in results]
    validity_counts = Counter(audit["status"] for audit in validity)
    for strategy in strategies:
        selected = [result for result in results if result["strategy"] == strategy]
        selected_validity = Counter(audit["status"] for result, audit in zip(results, validity)
                                    if result["strategy"] == strategy)
        families: dict[str, list] = defaultdict(list)
        for result in selected:
            families[result["family"]].append(result)
        family_scores = {
            family: {"variants": len(items), "correct": sum(item["judge"]["correct"] for item in items),
                     "accuracy": sum(item["judge"]["correct"] for item in items) / len(items)}
            for family, items in sorted(families.items())
        }
        by_strategy[strategy] = {
            "attempted_cases": len(selected), "completed_cases": sum(result["judge"]["completed"] for result in selected),
            "correct_cases": sum(result["judge"]["correct"] for result in selected),
            "case_accuracy": sum(result["judge"]["correct"] for result in selected) / len(selected) if selected else None,
            "family_count": len(families), "families": family_scores,
            "family_macro_accuracy": sum(score["accuracy"] for score in family_scores.values()) / len(families) if families else None,
            "terminal_statuses": dict(Counter(result["state"].get("status", "exception") for result in selected)),
            "first_attempt_accepted": sum(result.get("first_attempt_accepted", False) for result in selected),
            "runs_with_citation_repair": sum(result.get("citation_repairs", 0) > 0 for result in selected),
            "usage": usage_summary([call for result in selected for call in result["calls"]]),
            "comparative_validity": dict(selected_validity),
        }
    return {"evidence_level": evidence_level, "provenance_calls": dict(provenance),
            "comparative_validity": {
                "status": "invalid" if validity_counts["invalid"] else "unverified" if validity_counts["unverified"] or not results else "valid",
                "run_counts": dict(validity_counts),
                "scope": "Memory-condition isolation only. Passing does not establish absence of other harness defects, semantic validity or statistical efficacy.",
                "denominator_policy": "All attempted runs, including failed, invalid and unverified runs, remain in the descriptive scores. Clean memory isolation is necessary but not sufficient for a strategy-effect interpretation.",
            },
            "sample_unit": "case_family", "independent_family_claim": False,
            "analysis": "Descriptive exploratory pilot only; family templates share design assumptions. No statistical significance or generalization claim.",
            "strategies": by_strategy, "usage": usage_summary(all_calls),
            "limitations": [
                "Support edges, evidence acceptance and retractions are benchmark supplied; natural-language dependency extraction is not tested.",
                "Every strategy starts from the same archive, but selected contexts differ. Retrieval is lexical plus recency, not a claim of state-of-the-art retrieval.",
                "Delay means intervening stored events; delayed_stale combines delay and resurfacing.",
                "No benchmark gold is sent to the model or completion verifier. Incorrect actions and failed runs remain in the denominator.",
                "Unknown usage is not zero; monetary cost and the human annotation effort are not measured.",
                "mechanism_only also covers insufficient model provenance and cannot support real-LLM efficacy claims.",
            ]}


def _snapshot_sources(directory: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Capture exact file bytes, then derive the hashes from those same bytes."""
    root = Path(__file__).resolve().parents[2]
    paths = [*sorted((root / "src" / "experience_loops").glob("*.py")), CASES_PATH,
             root / "pyproject.toml", root / "requirements-lock.txt"]
    hashes = {}
    source_hashes = {}
    for path in paths:
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        contents = path.read_bytes()
        target = directory / "source_snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(contents)
        digest = hashlib.sha256(contents).hexdigest()
        hashes[relative.as_posix()] = digest
        if path.suffix == ".py":
            source_hashes[path.name] = digest
    return source_hashes, hashes


def evaluate(model_factory: Callable[[], Any], output_dir: str | Path,
             strategies: tuple[str, ...] = STRATEGIES, case_limit: int | None = None,
             repeats: int = 1, max_context_chars: int = 16000,
             distractors: int = 0, prompt_style: str = "full",
             cases_path: str | Path | None = None) -> dict:
    strategies = tuple(strategies)
    if (not strategies or len(set(strategies)) != len(strategies)
            or set(strategies) - set(STRATEGIES + EXPERIMENTAL_STRATEGIES)):
        raise ValueError("Choose unique supported strategies")
    if case_limit is not None and (type(case_limit) is not int or case_limit <= 0):
        raise ValueError("case_limit must be a positive integer")
    if type(repeats) is not int or repeats <= 0:
        raise ValueError("repeats must be a positive integer")
    if type(max_context_chars) is not int or max_context_chars <= 0:
        raise ValueError("max_context_chars must be a positive integer")
    if type(distractors) is not int or distractors < 0:
        raise ValueError("distractors must be a non-negative integer")
    resolved_cases_path = Path(cases_path) if cases_path is not None else CASES_PATH
    document = load_cases(cases_path)
    cases_file_sha256 = hashlib.sha256(resolved_cases_path.read_bytes()).hexdigest()
    cases = document["cases"][:case_limit]
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError("Use a fresh empty output directory to avoid shared or overwritten trial state")
    from .runtime import ExperienceLoop, Limits, ToolSpec

    limits = Limits(max_steps=6, max_repairs=2, max_reported_tokens=120000, deadline_seconds=180,
                    max_context_chars=max_context_chars)
    versions = {}
    for name in ("langgraph", "langgraph-checkpoint-sqlite"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not_installed"
    schedule = [{"case_id": case["id"], "strategy_order": list(strategies[index % len(strategies):] + strategies[:index % len(strategies)])} for index, case in enumerate(cases)]
    source_hashes, artifact_hashes = _snapshot_sources(directory)
    manifest = {"benchmark": document, "selected_case_ids": [case["id"] for case in cases], "schedule": schedule,
                "limits": vars(limits), "python": platform.python_version(), "dependencies": versions,
                "source_sha256": source_hashes, "cases_path": str(resolved_cases_path),
                "cases_sha256": cases_file_sha256,
                "source_snapshot": "source_snapshot", "artifact_sha256": artifact_hashes,
                "planned_run_count": len(cases) * len(strategies) * repeats, "repeats": repeats,
                "distractors": distractors, "max_context_chars": max_context_chars,
                "prompt_style": prompt_style,
                "preprocessing": "Deterministic benchmark-supplied memory annotations, with zero preprocessing model calls. Human annotation cost is unmeasured."}
    _write(directory / "manifest.json", manifest)
    results, models_seen = [], []
    for case, scheduled in zip(cases, schedule):
        order = scheduled["strategy_order"]
        for slot in range(len(order) * repeats):
            strategy = order[slot % len(order)]
            repeat = slot // len(order) + 1
            run_dir = directory / case["id"] / (strategy if repeats == 1 else f"{strategy}-r{repeat}")
            run_dir.mkdir(parents=True)
            memory = MemoryStore(run_dir / "memory.sqlite")
            environment = PolicyEnvironment(run_dir / "environment.sqlite", case["target"])
            loop = recording = None
            tool_receipts = {}
            state = {"status": "exception", "reason": "trial did not start"}
            error = None
            started = time.monotonic()
            snapshot = build_memory(memory, case)
            if distractors:
                add_distractors(memory, distractors)
                snapshot = memory.snapshot()
            preparation_seconds = time.monotonic() - started
            _write(run_dir / "trial.json", {"case_id": case["id"], "strategy": strategy,
                                           "status": "running", "started_at": time.time()})
            try:
                model = model_factory()
                if any(model is prior for prior in models_seen):
                    raise ValueError("model_factory must create a fresh model for each run")
                models_seen.append(model)
                recording = _RecordingModel(model, run_dir / "calls")
                tool = ToolSpec("commit_policy", "Persist the chosen simulation policy. Arguments: restrict_access (boolean), deadline_check (boolean). Returns a durable receipt, not a correctness score. A successful commit ends the run; its policy is the answer.", environment.commit, environment.reconcile, idempotent=True,
                                progress_key=lambda result: result["policy"], terminal=True,
                                terminal_answer=lambda result: _encoded(result["policy"]))
                loop = ExperienceLoop(run_dir / "loop", memory, recording, tools=[tool],
                                      verifier=completion_verifier(environment), limits=limits,
                                      prompt_style=prompt_style)
                run_id = f"trial-{case['id']}-{strategy}" + ("" if repeats == 1 else f"-r{repeat}")
                state = loop.run(run_id, task_for(case), strategy=strategy,
                                 focus_subject=case["target"])
            except Exception as exc:
                error = {"type": type(exc).__name__, "message": str(exc)}
                state = {"status": "exception", "reason": str(exc)}
            finally:
                committed = environment.latest()
                if loop is not None:
                    observations = [observation for call in recording.calls
                                    for observation in call["context"].get("observations", [])]
                    observations.extend(state.get("observations", []))
                    for observation in observations:
                        action_id = observation.get("action_id")
                        receipt = loop.journal.get(action_id) if action_id else None
                        if receipt is not None:
                            tool_receipts[action_id] = receipt
                    loop.close()
                environment.close()
                memory.close()
            calls = recording.calls if recording else []
            feedback = state.get("feedback") or []
            result = {"case_id": case["id"], "family": case["family"], "strategy": strategy,
                      "repeat": repeat,
                      "first_attempt_accepted": not feedback,
                      "citation_repairs": sum(
                          "missing or no longer valid" in item or "cite only records about" in item
                          for item in feedback),
                      "strategy_order": scheduled["strategy_order"], "state": state, "calls": calls,
                      "case": case, "committed": committed, "judge": judge(case, state, committed),
                      "archive_sha256": hashlib.sha256(_encoded(snapshot).encode("utf-8")).hexdigest(),
                      "initial_memory": snapshot, "usage": usage_summary(calls), "error": error,
                      "tool_receipts": tool_receipts,
                      "comparative_validity": comparative_validity(calls, strategy, tool_receipts),
                      "elapsed_seconds": time.monotonic() - started, "preparation_seconds": preparation_seconds}
            _write(run_dir / "result.json", result)
            _write(run_dir / "trial.json", {"case_id": case["id"], "strategy": strategy,
                                           "status": "finished", "terminal_status": state.get("status"),
                                           "result": "result.json"})
            results.append(result)
    summary = summarize_results(results, strategies)
    summary["case_count"] = len(cases)
    summary["run_count"] = len(results)
    summary["output_directory"] = str(directory.resolve())
    summary["family_coverage"] = {
        family: {"selected_variants": sum(case["family"] == family for case in cases),
                 "available_variants": sum(case["family"] == family for case in document["cases"])}
        for family in sorted({case["family"] for case in cases})}
    _write(directory / "summary.json", summary)
    return summary
