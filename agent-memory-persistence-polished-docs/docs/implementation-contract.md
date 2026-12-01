# Implementation Contract

This repository began as a greenfield workspace built to evaluate and improve agent memory loops using public harnesses. It runs on **LangGraph** as its execution engine and does not modify any pre-existing private codebase. The scope covers evidence-conditioned memory revision, bounded action–observation–verification loops, crash recovery, and reproducible comparisons against strong, simple memory baselines.

## Module Responsibilities

- `memory.py`: SQLite ledger for evidence and derivations, selective revision, and unit tests.
- `actions.py`: SQLite action journal for receipts, idempotent replay, and crash recovery.
- `runtime.py`: LangGraph execution loop and independent completion verifier.
- `models.py`: Scripted mechanism probe and explicit LLM adapter interface.
- `benchmarks/`, `evaluation.py`: Matched evidence-revision scenarios and evaluation harness.
- `longitudinal.py`: Multi-stage experience, correction, and recurrence runs over a shared store across fresh model sessions.

**Strict Guardrails**: Never store API secrets in repository files. Scripted runs test plumbing and mechanisms only—never report them as LLM behavioral results. Model-generated support links are hypotheses, not proof of internal neural causality. Invalidating a supporting record makes a conclusion *unsupported* (`stale`), not automatically *false*. Real-model evaluation begins only after the execution harness is verified end-to-end.

## Memory Store API (`memory.py`)

`MemoryStore(path)` manages a SQLite connection (released via `close()`). All public methods return JSON-serializable dictionaries.

- `revision` (property): Monotonic integer incremented on actual state mutations.
- `snapshot() -> dict`: Consistent single-read snapshot of all records and the current revision.
- `put_evidence(id, text, subject, dimension, source, accepted=True) -> dict`
- `derive(id, text, subject, dimension, support_sets, expected_revision=None, kind="belief") -> dict`
- `retract(target_id, correction_id, expected_revision=None) -> list[str]`
- `get(id) -> dict | None` and `records() -> list[dict]` (in deterministic insertion order).

**Invariants**:
- Every record stores `id`, `kind`, `text`, `subject`, `dimension`, `source`, `status`, and `support_sets`.
- Evidence is either `active` or `unaccepted`. A derived record stays `active` if and only if at least one of its `support_sets` consists entirely of `active` records (OR across sets, AND within each set).
- `retract()` marks the target `retracted` and propagates support loss as `stale` to dependent records, leaving alternative support paths and unrelated records intact. Only an `active` evidence record matching the target's `subject` and `dimension` can authorize a retraction.
- Record IDs and payloads are immutable: identical replays are no-ops, while reusing an ID with a different payload raises an error. Derived records cannot reference themselves, missing records, or empty support sets. History is append-only (never destructively erased), and optimistic concurrency checks (`expected_revision`) share the same SQLite transaction as the write.

## Action Journal API (`actions.py`)

`ActionJournal(path)` manages a SQLite connection (released via `close()`).

- `prepare(action_id, tool, arguments) -> dict`: Immutable intent registration with idempotent replay.
- `get(action_id) -> dict | None`
- `execute(action_id, executor, reconcile=None, idempotent=False, precondition=None) -> dict`

**Execution & Recovery Semantics**:
- `executor(arguments, action_id)` returns JSON-serializable data, using `action_id` as a stable idempotency key. Each receipt stores `action_id`, `tool`, `arguments`, `status`, `result`, and `error`.
- Status `in_flight` is persisted *before* calling `executor`. A crash or exception after dispatch is treated as an ambiguous outcome (`unknown`), never as confirmed failure.
- Re-entering an `in_flight` or `unknown` action calls `reconcile(arguments, action_id)` first (if provided), which returns `{"status": "succeeded", "result": ...}`, `{"status": "not_found"}`, or `{"status": "unknown"}`. Replay is permitted only on a definitive `not_found` or when `idempotent=True` (explicit provider idempotency contract); otherwise the journal returns `unknown` without re-firing the side effect.
- Completed receipts are reused directly. Local concurrency locks prevent two callers from dispatching the same action simultaneously, though the journal does **not** guarantee exactly-once delivery to arbitrary remote services.
- If `precondition` is provided, it runs after reconciliation and right before any new dispatch. A later precondition failure never erases an already confirmed receipt, and this local check is not a distributed atomic transaction across remote services and SQLite.

## Model & Runtime Contract (`models.py`, `runtime.py`)

- `Model.generate(context, max_output_tokens)` returns a proposed decision plus token usage and provider metadata. Models propose actions; registered executors run them.
- `ExperienceLoop.run(run_id, task, strategy, subject=None, dimension=None)` checkpoints every LangGraph node and rejects reusing a `run_id` with mismatched inputs. Ambiguous model call outcomes are not blindly retried. Usage is keyed by invocation ID so crash recovery fills in missing figures without double-counting.
- `ToolSpec.progress_key(result)` optionally extracts substantive state fields for stagnation detection while full receipts stay archived. If this host callback throws after a tool succeeds, the run halts with `tool_configuration_error` and preserves the confirmed receipt.
- Memory scope filters (`subject`, `dimension`, and strategy rules) apply uniformly to initial context, `recall`, and citations. Only confirmed tool action IDs from the *current* run may support completion; model-call receipts, fabricated IDs, and receipts from other runs are rejected. Applications must supply a domain verifier—the default runtime check only verifies that an answer and valid references exist.

## Acceptance Criteria

A complete implementation must demonstrate: real LangGraph integration, persistent checkpointing, bounded retries/steps, stagnation termination, independent completion verification, selective multi-path revision, strict scope isolation, crash/ambiguous-outcome recovery, comparisons against simple baselines, complete known-cost accounting, source/version provenance, and regression tests. Real-model efficacy remains unproven until supported by controlled live-model runs.
