# Implementation contract

The user asked to research and optimize existing loops using public harnesses. The workspace started empty. Reuse LangGraph as the actual execution engine; do not claim to have modified a pre-existing private project. Scope: evidence-conditioned memory revision, bounded action/observation/verification loops, persistent recovery, and reproducible comparisons with strong simple memory baselines.

## Modules and ownership

- `memory.py`: SQLite evidence/derivation ledger, selective revision and tests.
- `actions.py`: SQLite action receipts, recovery and tests.
- `runtime.py`: LangGraph loop and independent completion verifier.
- `models.py`: scripted mechanism probe and explicit model adapter.
- `benchmarks/`, `evaluation.py`: matched evidence-revision scenarios and honest measurements.
- `longitudinal.py`: same-store experience, correction and recurrence across fresh model sessions.

No API secrets belong in project files. Synthetic scripted runs verify mechanisms; they must never be reported as LLM behavior results. Model-generated support edges are hypotheses, not proof of actual neural causal influence. A memory invalidation makes a conclusion unsupported, not automatically false. The goal includes testing a real model once a usable execution route is established.

## Memory public API

`MemoryStore(path)` owns a SQLite connection; `close()` releases it. Public methods return JSON-serializable dictionaries.

- `revision` property: monotonic integer for actual mutations.
- `snapshot() -> dict`: records and their revision from a single consistent read.
- `put_evidence(id, text, subject, dimension, source, accepted=True) -> dict`.
- `derive(id, text, subject, dimension, support_sets, expected_revision=None, kind="belief") -> dict`.
- `retract(target_id, correction_id, expected_revision=None) -> list[str]`.
- `get(id) -> dict | None` and `records() -> list[dict]` in deterministic insertion order.

Each record has `id`, `kind`, `text`, `subject`, `dimension`, `source`, `status`, and `support_sets`. Evidence is `active` or `unaccepted`; derivations are `active` only if at least one support set consists entirely of active records. Alternatives are OR; members of a set are AND. Retraction marks its target `retracted` and propagates loss of support as `stale`, preserving alternatives and unrelated records. Only an active evidence record scoped to the same subject and dimension can authorize a retraction. Record IDs and payloads are immutable: identical replays are no-ops; ID reuse with a different payload fails. A derived record cannot cite itself, missing records, or an empty support set. No destructive history erasure. Expected revision checks and writes must share one transaction.

## Actions public API

`ActionJournal(path)` owns a SQLite connection; `close()` releases it.

- `prepare(action_id, tool, arguments) -> dict`: immutable input, idempotent replay.
- `get(action_id) -> dict | None`.
- `execute(action_id, executor, reconcile=None, idempotent=False, precondition=None) -> dict`.

`executor(arguments, action_id)` returns JSON data. The stable ID is an idempotency key. A receipt contains `action_id`, `tool`, `arguments`, `status`, `result`, and `error`. Persist `in_flight` before invoking executor. A crash or an exception after dispatch is an ambiguous outcome, not evidence of failure. Re-entry for `in_flight`/`unknown` first invokes `reconcile(arguments, action_id)` if supplied; it returns `{"status":"succeeded", "result": ...}`, `{"status":"not_found"}`, or `{"status":"unknown"}`. Only definitive `not_found`, or a provider with an explicit idempotent contract using the same ID, permits replay. Otherwise return `unknown` without firing the side effect again. A completed receipt is reused. Concurrent ownership must prevent two callers dispatching the same action simultaneously. Do not claim exactly-once delivery to an arbitrary external service.

The optional precondition is checked after reconciliation and immediately before each new dispatch. An already confirmed action is never erased by a later failed precondition. This local check is not an atomic fence spanning a remote service and the memory database.

## Model and runtime contract

`Model.generate(context, max_output_tokens)` returns a decision plus usage and provider metadata. The model proposes actions; registered executors perform them. `ExperienceLoop.run(run_id, task, strategy, subject=None, dimension=None)` checkpoints each node and rejects reuse of a run ID with different inputs. Unknown model outcomes are not blindly retried. Usage is keyed by invocation ID so recovery replaces missing amounts rather than double counting a call.

`ToolSpec.progress_key(result)` optionally projects the substantive fields used for stagnation detection. Full results remain journaled. If that host callback fails after a successful action, the run stops with `tool_configuration_error` and retains the successful receipt.

Memory-condition filters apply to initial context, `recall`, and citations. Successful current-run tool action IDs may support completion; model-call receipts, fabricated IDs and other runs' actions may not. An application verifier must check actual task completion; the default runtime check alone only verifies answer presence and supplied references.

## Completion evidence

Required: actual LangGraph integration; persistent state; bounded retries/steps; no-progress termination; final-answer verification; selective revision including multiple support paths; scope separation; crash/ambiguous-result recovery; simple baseline comparisons; full cost accounting where known; source/version provenance; meaningful regression tests. Real-model behavioral efficacy remains unproven until actual controlled model runs support it.
