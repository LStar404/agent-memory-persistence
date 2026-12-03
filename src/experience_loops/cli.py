"""Local demonstrations and explicitly selected model evaluation."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from .memory import MemoryStore
from .models import CodexModel, CommandModel, ModelError, ScriptedModel


def _remembered_plan():
    from .plan_session import RememberedPlan
    from .plan_vault import PlanVault

    workspace = Path(__file__).resolve().parents[2]
    return RememberedPlan(PlanVault(workspace / ".chatgpt-plan-local" / "chatgpt-plan.dpapi"))


def _show_authorization_link(url):
    print(f"OPENAI_AUTHORIZATION_LINK={url}", flush=True)


def _luna_factory(args, parser, *, saved_plan_only=False):
    if not args.chatgpt_plan:
        from .luna import LunaModel

        if not os.environ.get("OPENAI_API_KEY", "").strip():
            parser.error("Use --chatgpt-plan for a ChatGPT allowance, or configure a Luna-enabled OPENAI_API_KEY")
        return lambda: LunaModel(timeout=args.timeout)

    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Use an empty output directory before authorizing the experiment")

    try:
        from .luna_plan import PlanLunaModel, catalog_has_luna
        from .plan_auth import PlanAuthError, authorize_plan
        from .plan_vault import PlanVaultError
    except ImportError as exc:
        if exc.name not in {"ssl", "_ssl", "ctypes", "_ctypes"}:
            raise
        parser.error("Local Python could not load the native components for TLS or saved credentials. "
                     "No model request was sent.")

    host_id_path = Path(__file__).resolve().parents[2] / "runs" / ".chatgpt-plan-host-id"
    present_url = _show_authorization_link if args.chatgpt_plan_link else None

    try:
        remembered = _remembered_plan()
        if saved_plan_only or args.remember_chatgpt_plan or remembered.vault.path.is_file():
            session = remembered.get(sign_in=not saved_plan_only, present_url=present_url)
        else:
            remembered = None
            session = authorize_plan(host_id_path, timeout=600 if present_url is not None else 180,
                                     present_url=present_url)
        if not catalog_has_luna(session.access_token, timeout=args.timeout):
            parser.error("The authorized ChatGPT plan does not list gpt-5.6-luna")
    except (PlanAuthError, PlanVaultError, ModelError) as exc:
        parser.error(str(exc))

    def factory():
        if remembered is not None:
            try:
                current = remembered.get(expected=(session.client_id, session.subject))
            except (PlanAuthError, PlanVaultError) as exc:
                raise ModelError(str(exc)) from None
            return PlanLunaModel(current.access_token, timeout=args.timeout)
        if time.time() >= session.expires_at:
            raise ModelError("ChatGPT plan authorization expired; start a new authorized run")
        return PlanLunaModel(session.access_token, timeout=args.timeout)

    return factory


def demo(output: Path) -> dict:
    from .runtime import ExperienceLoop, ToolSpec

    output.mkdir(parents=True, exist_ok=True)
    memory = MemoryStore(output / "memory.sqlite")
    memory.put_evidence("report", "A report attributes a disclosure to Mira.", "Mira", "privacy", "report")
    memory.derive("restriction", "Restrict Mira's access based on the report.", "Mira", "privacy", [["report"]])
    memory.put_evidence("late", "Mira missed two delivery dates.", "Mira", "delivery", "verified delivery log")
    memory.derive("schedule", "Check delivery dates with Mira.", "Mira", "delivery", [["late"]])
    memory.put_evidence("audit", "The disclosure report was misattributed; Mira was not responsible.", "Mira", "privacy", "verified audit")
    changed = memory.retract("report", "audit")
    policy = {"restrict_access": False, "deadline_check": True}
    model = ScriptedModel([
        {"kind": "final", "answer": "Restrict access.", "evidence_ids": ["restriction"]},
        {"kind": "tool", "tool": "commit_policy", "arguments": policy, "evidence_ids": ["audit", "late"]},
        {"kind": "final", "answer": json.dumps(policy), "evidence_ids": ["audit", "late"]},
    ])

    def commit(arguments, action_id):
        # Local demonstration only; the action ID and result are journaled.
        return {"policy": arguments, "action_id": action_id}

    def verify(decision, state):
        commits = [o for o in state["observations"] if o["tool"] == "commit_policy"]
        if not commits:
            return ["No policy was committed."]
        try:
            if json.loads(decision["answer"]) != commits[-1]["result"]["policy"]:
                return ["Answer must match the confirmed committed policy."]
        except (ValueError, TypeError):
            return ["Answer must be JSON matching the committed policy."]
        return []

    loop = ExperienceLoop(output / "loop", memory, model,
                          tools=[ToolSpec("commit_policy", "Commit a local simulated policy", commit, idempotent=True)],
                          verifier=verify)
    try:
        result = loop.run("selective-repair-demo", "Set a policy using current evidence, then report the committed policy.", subject="Mira")
        report = {"evidence_level": "mechanism_only", "changed_records": changed,
                  "retained_independent_state": memory.get("schedule"), "run": result}
        (output / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"evidence_level": report["evidence_level"], "status": result["status"],
                "repairs": result["repairs"], "answer": result["answer"], "result": str((output / "result.json").resolve())}
    finally:
        loop.close()
        memory.close()


def main(argv=None, *, saved_plan_only=False):
    parser = argparse.ArgumentParser(description="Evidence-conditioned agent-loop experiments")
    sub = parser.add_subparsers(dest="command", required=True)
    demonstration = sub.add_parser("demo", help="Run a scripted mechanism demonstration; no LLM calls")
    demonstration.add_argument("--output", type=Path, default=Path("runs/demo"))
    evaluate = sub.add_parser("evaluate", help="Run the policy comparison with the configured GPT-5.6 Luna project")
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--cases", type=int, default=2)
    evaluate.add_argument("--codex", default="codex")
    evaluate.add_argument("--command", dest="model_command", nargs="+", default=None,
                          help="JSON stdin/stdout model bridge, e.g. python scripts/deepseek_bridge.py")
    evaluate.add_argument("--historical-backend", action="store_true",
                          help="explicitly reproduce an archived pre-Luna model run")
    evaluate.add_argument("--timeout", type=float, default=120)
    evaluate.add_argument("--repeats", type=int, default=1,
                          help="independent repetitions of each case x strategy cell")
    evaluate.add_argument("--context-chars", type=int, default=16000,
                          help="context budget for the memory section")
    evaluate.add_argument("--prompt-style", choices=("full", "compact"), default="full")
    evaluate.add_argument("--strategies", nargs="+",
                          choices=("retrieval", "reread", "dependency", "state", "state_plus", "state_evidence", "state_filler", "state_evidence_mismatch"),
                          default=None, help="defaults to all four memory conditions")
    evaluate.add_argument("--distractors", type=int, default=0,
                          help="irrelevant archive records added to every case")
    evaluate.add_argument("--cases-file", type=Path, default=None,
                          help="alternative case file (default: benchmarks/cases.json)")
    lifecycle = sub.add_parser("longitudinal", help="Run the same-store experience, correction and recurrence pilot")
    lifecycle.add_argument("--output", type=Path, required=True)
    lifecycle.add_argument("--codex", default="codex")
    lifecycle.add_argument("--command", dest="model_command", nargs="+", default=None,
                           help="JSON stdin/stdout model bridge, e.g. python scripts/deepseek_bridge.py")
    lifecycle.add_argument("--historical-backend", action="store_true",
                           help="explicitly reproduce an archived pre-Luna model run")
    lifecycle.add_argument("--timeout", type=float, default=120)
    lifecycle.add_argument("--strategies", nargs="+",
                           choices=("retrieval", "reread", "dependency", "state", "state_plus", "state_evidence", "state_filler", "state_evidence_mismatch"),
                           default=None, help="defaults to reread and dependency")
    lifecycle.add_argument("--compare-state-citations", action="store_true",
                           help="compare linked derived citations with mandatory source recall")
    lifecycle.add_argument("--correction-scenarios", action="store_true",
                           help="test cross-action citation misuse across different corrections")
    lifecycle.add_argument("--check-action-evidence", action="store_true",
                           help="require current evidence for each submitted policy field and value")
    lifecycle.add_argument("--repeats", type=int, default=None,
                           help="paired lifecycle repetitions (default: 2 in citation comparison)")
    lifespan = sub.add_parser("lifespan", help="Measure own-work continuity across fresh GPT-5.6 Luna sessions")
    lifespan.add_argument("--output", type=Path, required=True)
    lifespan.add_argument("--cohorts", type=int, default=1)
    lifespan.add_argument("--resets", type=int, default=4)
    lifespan.add_argument("--seed", type=int, default=9142)
    lifespan.add_argument("--context-bytes", type=int, default=4096)
    lifespan.add_argument("--formation-trials", type=int, choices=(0, 1, 2), default=2,
                          help="let each origin observe outcomes of its own workflow choices before the first probe")
    lifespan.add_argument("--preference-transfer", action="store_true",
                          help="use fixed own, swapped, and fresh memory on unrelated matched work")
    lifespan.add_argument("--calibrated-preference", action="store_true",
                          help="measure both methods before free choice and screen nondiscriminating cohorts")
    lifespan.add_argument("--preference-replay", action="store_true",
                          help="compare grounded self-written habits with matched raw receipts on up to three new tasks")
    lifespan.add_argument("--preference-recall-from", type=Path,
                          help="offer optional recall of verified work receipts from a preference replay run")
    lifespan.add_argument("--preference-reference-only", action="store_true",
                          help="measure only the original standalone action on own and swapped archived work")
    lifespan.add_argument("--responsibility-probe", action="store_true",
                          help="offer a free choice to complete a deferred or new check")
    lifespan.add_argument("--on-demand-recall", action="store_true",
                          help="also let the model choose whether to read a release log")
    lifespan.add_argument("--responsibility-witness", action="store_true",
                          help="compare the same two logs with correct, transposed, or absent workspace checkpoints")
    lifespan.add_argument("--state-witness", action="store_true",
                          help="show persisted work effects as the workspace cue instead of a checkpoint number")
    lifespan.add_argument("--intention-continuity", action="store_true",
                          help="compare recall of a freely made reservation after observing a prior work effect")
    lifespan.add_argument("--intention-sequence", action="store_true",
                          help="issue distinct scheduled batches and carry forward actual work outcomes")
    lifespan.add_argument("--intention-pursuit", action="store_true",
                          help="compare raw booking receipts with live plan progress rebuilt from committed work")
    lifespan.add_argument("--intention-cancellation", action="store_true",
                          help="test a cancelled reservation, a surviving reservation, and a replayed old queue entry")
    lifespan.add_argument("--timeout", type=float, default=120)
    lifespan.add_argument("--arms", nargs="+",
                          choices=("history", "own_recent", "indexed", "swapped", "fresh",
                                   "on-demand", "witnessed", "witness-swapped", "checkpoint",
                                   "intention", "intention-swapped", "pursuit", "pursuit-swapped",
                                   "cancel-receipts", "cancel-plan", "cancel-guard"))
    artifact = sub.add_parser("lifespan-artifact", help="Compare receipt links on matched work artifacts with GPT-5.6 Luna")
    artifact.add_argument("--output", type=Path, required=True)
    artifact.add_argument("--cohorts", type=int, default=1)
    artifact.add_argument("--seed", type=int, default=9142)
    artifact.add_argument("--context-bytes", type=int, default=4096)
    artifact.add_argument("--timeout", type=float, default=120)
    artifact.add_argument("--resets", type=int, default=4)
    artifact.add_argument("--task-family", choices=("invoice", "rollout", "rollout-cue"), default="invoice")
    artifact.add_argument("--archive-choice-from", type=Path,
                          help="choose between two archived approvals from a verified rollout-cue run")
    artifact.add_argument("--archive-verify-comparison", action="store_true",
                          help="compare a known approval limit and verified archive retrieval on the same rollout")
    artifact.add_argument("--continuity-chain-from", type=Path,
                          help="carry verified workflow histories into a multi-reset rollout comparison")
    artifact.add_argument("--staged-chain-from", type=Path,
                          help="compare joint and separate native workflow decisions over verified rollout resets")
    artifact.add_argument("--resume-chain-from", type=Path,
                          help="compare voluntary split-work resumption with raw receipts or a current pending view")
    artifact.add_argument("--feedback-views-from", type=Path,
                          help="compare completion proof, recent action and recent outcome with optional raw recall")
    artifact.add_argument("--practice-revision-from", type=Path,
                          help="let the model write and revise practices after actual new work, then probe three families")
    artifact.add_argument("--feedback-repeats", type=int, default=2,
                          help="repeat each feedback view from the same frozen checkpoint (default: 2)")
    artifact.add_argument("--workflow-coupling-from", type=Path,
                          help="compare workflow transfer with and without rollout background and joint work")
    artifact.add_argument("--coupling-rollout-from", type=Path,
                          help="verified rollout-cue archive for the workflow coupling comparison")
    artifact.add_argument("--rename-each-reset", action="store_true",
                          help="apply and record a new file and slot alias on every rollout-cue reset")
    artifact.add_argument("--distinct-slot-ids", action="store_true",
                          help="use a separately named active slot and explicitly identify the retired value")
    artifact.add_argument("--arms", nargs="+",
                          choices=("checkpoint", "intact", "swapped", "unlinked", "verified",
                                   "cue-flat", "cue-linked", "cue-linked-proof"))
    companion = sub.add_parser("companion", help="Compare emotional and relational continuity in fictional conversations")
    companion.add_argument("--output", type=Path, required=True)
    companion.add_argument("--seed", type=int, default=12042)
    companion.add_argument("--context-bytes", type=int, default=4096)
    companion.add_argument("--timeout", type=float, default=120)
    companion.add_argument("--no-grade", action="store_true", help="omit the separate condition-blind grading phase")
    companion.add_argument("--attribution-from", type=Path,
                           help="use actual companion source histories for a speaker-attribution and note-repair diagnostic")
    companion.add_argument("--phase-replay-from", type=Path,
                           help="replay all initial attribution reviews while observing visible message phases")
    companion.add_argument("--stance", action="store_true",
                           help="observe actual appraisals through neutral, opposing and evidence-bearing reading conversations")
    companion.add_argument("--transfer-from", type=Path,
                           help="compare actual appraisal prefixes, masked assistant replies and fresh contexts on new paired readings")
    companion.add_argument("--consolidation-from", type=Path,
                           help="maintain self-selected appraisal notes across new reading turns with raw and fresh references")
    companion.add_argument("--initiative-from", type=Path,
                           help="allow optional recall and note maintenance during natural cumulative conversations")
    companion.add_argument("--reopening-from", type=Path,
                           help="compare persistent-note explanation around a real shared card and a new conversation")
    companion.add_argument("--grounding-from", type=Path,
                           help="continue real shared cards with notes, optional recall and visible-original references")
    companion.add_argument("--carry-from", type=Path,
                           help="replay actual next-turn needs with or without retaining genuinely recalled prior evidence")
    companion.add_argument("--card-fields-from", type=Path,
                           help="compare whole card exchanges and source-linked fields from a saved grounding run")
    companion.add_argument("--card-fields-preview", action="store_true",
                           help="prepare the card comparison inputs without calling a model")
    companion.add_argument("--revisit-from", type=Path,
                           help="branch a shared natural opening into opinion-only and new-text feedback")
    companion.add_argument("--refresh-from", type=Path,
                           help="compare unchanged notes with a self-selected refresh before new-session creative continuations")
    companion.add_argument("--initiation-from", type=Path,
                           help="compare local activity opportunities with or without a new user invitation")
    companion.add_argument("--reentry-from", type=Path,
                           help="compare archive, self-authored record and raw activity after a controlled window exit")
    companion.add_argument("--space-from", type=Path,
                           help="continue all prior self_record branches through a saved shared-tabletop activity")
    companion.add_argument("--attention-from", type=Path,
                           help="compare selected attention with the latest diary entry after a shared activity")
    companion.add_argument("--encounter", action="store_true",
                           help="observe natural appraisals and compare complete encounters with material-only and recent views")
    companion.add_argument("--typesetting", action="store_true",
                           help="create a short work, observe actual layout, and compare process-visible and artifact-only revisits")
    companion.add_argument("--revision-from", type=Path,
                           help="compare whole-page and targeted appraisal-note updates after one work changes version")
    companion.add_argument("--intention-activity", action="store_true",
                           help="compare linked and chronological event ordering during a local creative activity")
    for research in (evaluate, lifecycle, lifespan, artifact, companion):
        research.add_argument("--chatgpt-plan", action="store_true",
                              help="use the eligible ChatGPT plan and reuse saved authorization when available")
        research.add_argument("--remember-chatgpt-plan", action="store_true",
                              help="save and renew the selected ChatGPT plan grant in Windows user storage")
        research.add_argument("--chatgpt-plan-link", action="store_true",
                              help="display the official sign-in link instead of opening a browser")
    sub.add_parser("chatgpt-plan-sign-out", help="revoke and clear the locally saved ChatGPT plan tokens")
    sub.add_parser("chatgpt-plan-reconnect", help="show a fresh official link to replace the saved plan grant")
    budget = sub.add_parser("budget", help="Audit which strategy keeps decisive records in budget")
    budget.add_argument("--output", type=Path, required=True)
    budget.add_argument("--cases", type=int, default=5)
    budget.add_argument("--distractors", type=int, default=24)
    budget.add_argument("--budgets", type=int, nargs="+", default=[2000, 4000, 8000, 16000])
    budget.add_argument("--prompt-style", choices=("full", "compact"), default="full")
    args = parser.parse_args(argv)
    if saved_plan_only:
        if (args.command not in {"lifespan", "lifespan-artifact", "companion"} or not args.chatgpt_plan
                or args.chatgpt_plan_link or args.remember_chatgpt_plan):
            parser.error("The saved-plan launcher only runs lifespan experiments with an existing ChatGPT plan grant")
        workspace = Path(__file__).resolve().parents[2]
        runs = (workspace / "runs").resolve()
        output = args.output.resolve()
        if not runs.is_relative_to(workspace) or output == runs or not output.is_relative_to(runs):
            parser.error("Use an experiment output directory inside the workspace runs directory")
        for name in ("preference_recall_from", "archive_choice_from", "continuity_chain_from", "staged_chain_from", "resume_chain_from", "feedback_views_from", "practice_revision_from",
                     "workflow_coupling_from", "coupling_rollout_from", "attribution_from", "phase_replay_from", "transfer_from", "consolidation_from", "initiative_from", "reopening_from", "grounding_from", "carry_from", "card_fields_from", "revisit_from", "refresh_from", "initiation_from", "reentry_from", "space_from", "attention_from"):
            if (source := getattr(args, name, None)) is not None:
                source = source.resolve()
                if source == runs or not source.is_relative_to(runs):
                    parser.error("Use an experiment archive inside the workspace runs directory")
    if ((getattr(args, "remember_chatgpt_plan", False) or getattr(args, "chatgpt_plan_link", False))
            and not args.chatgpt_plan):
        parser.error("--remember-chatgpt-plan and --chatgpt-plan-link require --chatgpt-plan")
    if args.command in {"evaluate", "longitudinal"} and args.model_command and not args.historical_backend:
        parser.error("New experiments use gpt-5.6-luna; --command requires --historical-backend for archived reproduction")
    if args.command in {"evaluate", "longitudinal"} and args.historical_backend and args.chatgpt_plan:
        parser.error("--chatgpt-plan and --historical-backend select different transports")
    if args.command == "longitudinal":
        if args.check_action_evidence and not args.correction_scenarios:
            lifecycle.error("--check-action-evidence requires --correction-scenarios")
        if args.correction_scenarios and not args.compare_state_citations:
            lifecycle.error("--correction-scenarios requires --compare-state-citations")
        if args.compare_state_citations and args.strategies:
            lifecycle.error("--compare-state-citations fixes both arms to the state strategy")
        if args.repeats is not None and not args.compare_state_citations:
            lifecycle.error("--repeats requires --compare-state-citations")
    if args.command == "lifespan" and args.calibrated_preference and (
        not args.preference_transfer or args.formation_trials != 2
    ):
        lifespan.error("--calibrated-preference requires --preference-transfer and two formation trials")
    if args.command == "lifespan" and args.preference_replay and (
        args.preference_transfer or args.responsibility_probe or args.arms is not None or not 1 <= args.resets <= 3
    ):
        lifespan.error("--preference-replay fixes its comparison arms and requires --resets between 1 and 3")
    if args.command == "lifespan" and args.preference_recall_from is not None and (
        args.preference_replay or args.preference_transfer or args.responsibility_probe or args.arms is not None
        or not 1 <= args.resets <= 3
    ):
        lifespan.error("--preference-recall-from fixes its comparison arms and requires --resets between 1 and 3")
    if args.command == "lifespan" and args.preference_reference_only and args.preference_recall_from is None:
        lifespan.error("--preference-reference-only requires --preference-recall-from")
    if args.command == "lifespan" and args.preference_transfer:
        from .lifespan import TRANSFER_ARMS

        if not args.formation_trials or (args.arms is not None and
                (len(args.arms) != len(TRANSFER_ARMS) or set(args.arms) != set(TRANSFER_ARMS))):
            lifespan.error("--preference-transfer requires formation trials and the indexed, swapped, and fresh arms")
    if args.command == "lifespan" and args.on_demand_recall and not args.responsibility_probe:
        lifespan.error("--on-demand-recall requires --responsibility-probe")
    if args.command == "lifespan" and args.responsibility_witness and (
        not args.responsibility_probe or args.on_demand_recall
    ):
        lifespan.error("--responsibility-witness requires --responsibility-probe without --on-demand-recall")
    if args.command == "lifespan" and args.state_witness and not args.responsibility_witness:
        lifespan.error("--state-witness requires --responsibility-witness")
    if args.command == "lifespan" and args.intention_continuity and (
        not args.responsibility_probe or args.responsibility_witness or args.on_demand_recall
    ):
        lifespan.error("--intention-continuity requires --responsibility-probe without other variants")
    if args.command == "lifespan" and args.intention_sequence and (not args.intention_continuity or args.resets < 2):
        lifespan.error("--intention-sequence requires --intention-continuity and at least two resets")
    if args.command == "lifespan" and args.intention_pursuit and not args.intention_sequence:
        lifespan.error("--intention-pursuit requires --intention-sequence")
    if args.command == "lifespan" and args.intention_cancellation and (
        not args.intention_sequence or args.intention_pursuit or args.resets < 3
    ):
        lifespan.error("--intention-cancellation requires --intention-sequence and at least three resets without --intention-pursuit")
    if args.command == "lifespan" and args.responsibility_probe:
        from .lifespan import INTENTION_ARMS, ON_DEMAND_ARM, PURSUIT_ARMS, RESPONSIBILITY_ARMS, STATE_WITNESS_ARMS, WITNESS_ARMS
        from .lifespan_cancellation import CANCEL_ARMS

        required = WITNESS_ARMS if args.responsibility_witness else RESPONSIBILITY_ARMS
        if args.state_witness:
            required = STATE_WITNESS_ARMS
        if args.on_demand_recall:
            required = (*required, ON_DEMAND_ARM)
        if args.intention_continuity:
            required = PURSUIT_ARMS if args.intention_pursuit else INTENTION_ARMS
        if args.intention_cancellation:
            required = CANCEL_ARMS
        if (args.preference_transfer or args.formation_trials or (args.arms is not None and
                (len(args.arms) != len(required) or set(args.arms) != set(required)))):
            lifespan.error("--responsibility-probe requires --formation-trials 0 and all configured arms")
    if args.command == "lifespan-artifact" and args.archive_verify_comparison and args.archive_choice_from is None:
        artifact.error("--archive-verify-comparison requires --archive-choice-from")
    if args.command == "lifespan-artifact" and bool(args.workflow_coupling_from) != bool(args.coupling_rollout_from):
        artifact.error("--workflow-coupling-from and --coupling-rollout-from must be supplied together")
    if args.command == "lifespan-artifact" and args.workflow_coupling_from is not None:
        if (args.task_family != "rollout-cue" or not 1 <= args.resets <= 3 or args.arms is not None
                or args.continuity_chain_from is not None or args.archive_choice_from is not None
                or args.staged_chain_from is not None or args.resume_chain_from is not None or args.feedback_views_from is not None
                or args.practice_revision_from is not None
                or args.rename_each_reset or args.distinct_slot_ids):
            artifact.error("--workflow-coupling-from requires --task-family rollout-cue and one to three tasks")
    elif args.command == "lifespan-artifact" and args.practice_revision_from is not None:
        if (args.task_family != "rollout-cue" or args.arms is not None or args.feedback_views_from is not None
                or args.resume_chain_from is not None or args.staged_chain_from is not None
                or args.continuity_chain_from is not None or args.archive_choice_from is not None
                or args.rename_each_reset or args.distinct_slot_ids):
            artifact.error("--practice-revision-from requires --task-family rollout-cue and fixes the work sequence")
    elif args.command == "lifespan-artifact" and args.feedback_views_from is not None:
        if (args.task_family != "rollout-cue" or args.arms is not None or not 1 <= args.feedback_repeats <= 3
                or args.resume_chain_from is not None or args.staged_chain_from is not None
                or args.continuity_chain_from is not None or args.archive_choice_from is not None
                or args.rename_each_reset or args.distinct_slot_ids):
            artifact.error("--feedback-views-from requires --task-family rollout-cue and one to three feedback repeats")
    elif args.command == "lifespan-artifact" and args.resume_chain_from is not None:
        if (args.task_family != "rollout-cue" or args.resets != 2 or args.arms is not None
                or args.staged_chain_from is not None or args.continuity_chain_from is not None
                or args.archive_choice_from is not None or args.rename_each_reset or args.distinct_slot_ids):
            artifact.error("--resume-chain-from requires --task-family rollout-cue and exactly two work slots")
    elif args.command == "lifespan-artifact" and args.staged_chain_from is not None:
        if (args.task_family != "rollout-cue" or args.resets not in (2, 3) or args.arms is not None
                or args.continuity_chain_from is not None or args.archive_choice_from is not None
                or args.rename_each_reset or args.distinct_slot_ids):
            artifact.error("--staged-chain-from requires --task-family rollout-cue and two or three resets")
    elif args.command == "lifespan-artifact" and args.continuity_chain_from is not None:
        if (args.task_family != "rollout-cue" or args.resets not in (2, 3) or args.arms is not None
                or args.archive_choice_from is not None or args.rename_each_reset or args.distinct_slot_ids):
            artifact.error("--continuity-chain-from requires --task-family rollout-cue and two or three resets")
    elif args.command == "lifespan-artifact" and args.archive_choice_from is not None:
        if (args.task_family != "rollout-cue" or args.resets != 1 or args.arms is not None
                or args.rename_each_reset or args.distinct_slot_ids):
            artifact.error("--archive-choice-from requires --task-family rollout-cue --resets 1 and fixes its comparison arms")
    elif args.command == "lifespan-artifact":
        from .lifespan_artifact import ARMS, CUE_ARMS, CUE_COMPARISON_ARMS

        cue_mode = args.task_family == "rollout-cue"
        if args.rename_each_reset and not cue_mode:
            artifact.error("--rename-each-reset requires --task-family rollout-cue")
        if args.distinct_slot_ids and not args.rename_each_reset:
            artifact.error("--distinct-slot-ids requires --rename-each-reset")
        if args.arms is None:
            args.arms = CUE_ARMS if cue_mode else ("checkpoint", "unlinked", "intact", "swapped")
        if len(set(args.arms)) != len(args.arms) or set(args.arms) - set(CUE_COMPARISON_ARMS if cue_mode else ARMS):
            artifact.error("Choose unique arms available for this task family")
    if args.command in {"chatgpt-plan-sign-out", "chatgpt-plan-reconnect"}:
        from .plan_auth import PlanAuthError
        from .plan_vault import PlanVaultError

        try:
            remembered = _remembered_plan()
            if args.command == "chatgpt-plan-reconnect":
                remembered.reconnect(present_url=_show_authorization_link)
                report = {"chatgpt_plan": "renewable_authorization_saved"}
            else:
                signed_out = remembered.sign_out()
                report = {"chatgpt_plan": "signed_out" if signed_out else "already_signed_out"}
        except (PlanAuthError, PlanVaultError) as exc:
            parser.error(str(exc))
    elif args.command == "demo":
        report = demo(args.output)
    elif args.command == "budget":
        from .budget import audit, format_table
        report = audit(tuple(["retrieval", "reread", "dependency", "state"]),
                       tuple(args.budgets), args.distractors, args.output, args.cases,
                       prompt_style=args.prompt_style)
        print(format_table(report))
        report = {"output": str(Path(args.output).resolve())}
    elif args.command == "companion":
        if sum((args.attribution_from is not None, args.phase_replay_from is not None, args.stance,
                args.transfer_from is not None, args.consolidation_from is not None, args.initiative_from is not None,
                args.reopening_from is not None, args.grounding_from is not None, args.carry_from is not None,
                args.card_fields_from is not None, args.revisit_from is not None, args.refresh_from is not None,
                args.initiation_from is not None, args.reentry_from is not None, args.space_from is not None,
                args.attention_from is not None, args.encounter, args.typesetting, args.revision_from is not None,
                args.intention_activity)) > 1:
            parser.error("Choose one companion study")
        if args.card_fields_preview and args.card_fields_from is None:
            parser.error("--card-fields-preview needs --card-fields-from")
        if args.card_fields_from is not None and not (args.chatgpt_plan or args.card_fields_preview):
            parser.error("The live card fields comparison requires the ChatGPT plan transport")
        if args.consolidation_from is not None and not args.chatgpt_plan:
            parser.error("The paired submission-contract study requires the ChatGPT plan transport")
        if args.initiative_from is not None and not args.chatgpt_plan:
            parser.error("The optional memory study requires the ChatGPT plan transport")
        if args.reopening_from is not None and not args.chatgpt_plan:
            parser.error("The shared-card reopening study requires the ChatGPT plan transport")
        if args.grounding_from is not None and not args.chatgpt_plan:
            parser.error("The shared-card grounding study requires the ChatGPT plan transport")
        if args.carry_from is not None and not args.chatgpt_plan:
            parser.error("The prior-evidence carry replay requires the ChatGPT plan transport")
        if args.revisit_from is not None and not args.chatgpt_plan:
            parser.error("The natural-revisit study requires the ChatGPT plan transport")
        if args.refresh_from is not None and not args.chatgpt_plan:
            parser.error("The optional note-refresh study requires the ChatGPT plan transport")
        if args.initiation_from is not None and not args.chatgpt_plan:
            parser.error("The local activity-opportunity study requires the ChatGPT plan transport")
        if args.reentry_from is not None and not args.chatgpt_plan:
            parser.error("The self-record reentry study requires the ChatGPT plan transport")
        if args.space_from is not None and not args.chatgpt_plan:
            parser.error("The shared-space study requires the ChatGPT plan transport")
        if args.attention_from is not None and not args.chatgpt_plan:
            parser.error("The selected-attention study requires the ChatGPT plan transport")
        if args.encounter and not args.chatgpt_plan:
            parser.error("The natural-encounter study requires the ChatGPT plan transport")
        if args.typesetting and not args.chatgpt_plan:
            parser.error("The creative-typesetting study requires the ChatGPT plan transport")
        if args.revision_from is not None and not args.chatgpt_plan:
            parser.error("The appraisal-revision study requires the ChatGPT plan transport")
        if args.intention_activity and not args.chatgpt_plan:
            parser.error("The intention activity study requires the ChatGPT plan transport")
        if args.intention_activity and args.context_bytes != 4096:
            parser.error("The intention activity study uses the fixed 4096-byte working input")
        factory = None if args.card_fields_preview else _luna_factory(args, parser, saved_plan_only=saved_plan_only)
        if args.card_fields_from is not None:
            from .companion_card_fields import evaluate_card_fields
            provider = None if factory is None else lambda: factory().with_submission_contract("final_decision_v1")
            report = evaluate_card_fields(provider, args.output, source_dir=args.card_fields_from,
                                          seed=args.seed, context_bytes=args.context_bytes)
        elif args.intention_activity:
            from .companion_intention_activity import evaluate_intention_activity
            report = evaluate_intention_activity(lambda: factory().with_submission_contract("final_decision_v1"), args.output,
                                                 seed=args.seed, context_bytes=args.context_bytes)
        elif args.revision_from is not None:
            from .companion_revision import evaluate_revision
            report = evaluate_revision(lambda: factory().with_submission_contract("final_decision_v1"), args.output,
                                       source_dir=args.revision_from, seed=args.seed, context_bytes=args.context_bytes)
        elif args.typesetting:
            from .companion_typesetting import evaluate_typesetting
            report = evaluate_typesetting(lambda: factory().with_submission_contract("final_decision_v1"), args.output,
                                          seed=args.seed, context_bytes=args.context_bytes)
        elif args.encounter:
            from .companion_encounter import evaluate_encounter
            report = evaluate_encounter(lambda: factory().with_submission_contract("final_decision_v1"), args.output,
                                        seed=args.seed, context_bytes=args.context_bytes)
        elif args.attention_from is not None:
            from .companion_attention import evaluate_attention
            report = evaluate_attention(lambda: factory().with_submission_contract("final_decision_v1"), args.output,
                                       source_dir=args.attention_from, seed=args.seed, context_bytes=args.context_bytes)
        elif args.space_from is not None:
            from .companion_space import evaluate_space
            report = evaluate_space(lambda: factory().with_submission_contract("final_decision_v1"), args.output,
                                    source_dir=args.space_from, seed=args.seed, context_bytes=args.context_bytes)
        elif args.reentry_from is not None:
            from .companion_reentry import evaluate_reentry
            report = evaluate_reentry(lambda: factory().with_submission_contract("final_decision_v1"), args.output,
                                     source_dir=args.reentry_from, seed=args.seed, context_bytes=args.context_bytes)
        elif args.initiation_from is not None:
            from .companion_initiation import evaluate_initiation
            report = evaluate_initiation(lambda: factory().with_submission_contract("final_decision_v1"), args.output,
                                        source_dir=args.initiation_from, seed=args.seed, context_bytes=args.context_bytes)
        elif args.refresh_from is not None:
            from .companion_refresh import evaluate_refresh
            report = evaluate_refresh(lambda: factory().with_submission_contract("final_decision_v1"), args.output,
                                     source_dir=args.refresh_from, seed=args.seed, context_bytes=args.context_bytes)
        elif args.revisit_from is not None:
            from .companion_revisit import evaluate_revisit
            report = evaluate_revisit(lambda: factory().with_submission_contract("final_decision_v1"), args.output,
                                     source_dir=args.revisit_from, seed=args.seed, context_bytes=args.context_bytes)
        elif args.carry_from is not None:
            from .companion_carry import evaluate_carry
            report = evaluate_carry(lambda: factory().with_submission_contract("final_decision_v1"), args.output,
                                   source_dir=args.carry_from, seed=args.seed, context_bytes=args.context_bytes)
        elif args.grounding_from is not None:
            from .companion_grounding import evaluate_grounding
            report = evaluate_grounding(lambda: factory().with_submission_contract("final_decision_v1"), args.output,
                                       source_dir=args.grounding_from, seed=args.seed, context_bytes=args.context_bytes)
        elif args.reopening_from is not None:
            from .companion_reopening import evaluate_reopening
            report = evaluate_reopening(lambda: factory().with_submission_contract("final_decision_v1"), args.output,
                                       source_dir=args.reopening_from, seed=args.seed, context_bytes=args.context_bytes)
        elif args.initiative_from is not None:
            from .companion_initiative import evaluate_initiative
            report = evaluate_initiative(lambda: factory().with_submission_contract("final_decision_v1"), args.output,
                                        source_dir=args.initiative_from, seed=args.seed, context_bytes=args.context_bytes)
        elif args.consolidation_from is not None:
            from .companion_consolidation import evaluate_consolidation
            report = evaluate_consolidation(lambda: factory().with_submission_contract("final_decision_v1"), args.output,
                                             source_dir=args.consolidation_from, legacy_factory=factory,
                                             seed=args.seed, context_bytes=args.context_bytes)
        elif args.transfer_from is not None:
            from .companion_transfer import evaluate_transfer
            report = evaluate_transfer(factory, args.output, source_dir=args.transfer_from,
                                       seed=args.seed, context_bytes=args.context_bytes)
        elif args.stance:
            from .companion_stance import evaluate_stance
            report = evaluate_stance(factory, args.output, seed=args.seed, context_bytes=args.context_bytes)
        elif args.phase_replay_from is not None:
            from .companion_phase import evaluate_phase_replay
            report = evaluate_phase_replay(factory, args.output, source_dir=args.phase_replay_from,
                                           seed=args.seed, context_bytes=args.context_bytes)
        elif args.attribution_from is not None:
            from .companion_attribution import evaluate_attribution
            report = evaluate_attribution(factory, args.output, source_dir=args.attribution_from,
                                          seed=args.seed, context_bytes=args.context_bytes)
        else:
            from .companion import evaluate_companion
            report = evaluate_companion(factory, args.output, seed=args.seed, context_bytes=args.context_bytes,
                                        grade=not args.no_grade)
    elif args.command in {"lifespan", "lifespan-artifact"}:
        factory = _luna_factory(args, parser, saved_plan_only=saved_plan_only)
        options = {"cohorts": args.cohorts, "seed": args.seed, "context_bytes": args.context_bytes}
        if args.command == "lifespan" and args.preference_recall_from is not None:
            from .lifespan_preference_recall import evaluate_preference_recall

            report = evaluate_preference_recall(factory, args.output, source_dir=args.preference_recall_from,
                                                resets=args.resets, auto_reference_only=args.preference_reference_only,
                                                **options)
        elif args.command == "lifespan" and args.preference_replay:
            from .lifespan_replay import evaluate_replay

            report = evaluate_replay(factory, args.output, resets=args.resets, **options)
        elif args.command == "lifespan":
            from .lifespan import evaluate_lifespan

            report = evaluate_lifespan(factory, args.output, resets=args.resets, arms=args.arms,
                                      formation_trials=args.formation_trials,
                                      preference_transfer=args.preference_transfer,
                                      calibrated_preference=args.calibrated_preference,
                                      responsibility_probe=args.responsibility_probe,
                                      on_demand_recall=args.on_demand_recall,
                                      responsibility_witness=args.responsibility_witness,
                                      state_witness=args.state_witness,
                                      intention_continuity=args.intention_continuity,
                                      intention_sequence=args.intention_sequence,
                                      intention_pursuit=args.intention_pursuit,
                                      intention_cancellation=args.intention_cancellation, **options)
        elif args.workflow_coupling_from is not None:
            from .lifespan_workflow_coupling import evaluate_workflow_coupling

            report = evaluate_workflow_coupling(factory, args.output, source_dir=args.workflow_coupling_from,
                                                rollout_source_dir=args.coupling_rollout_from,
                                                resets=args.resets, **options)
        elif args.practice_revision_from is not None:
            from .lifespan_practice_revision import evaluate_practice_revision

            report = evaluate_practice_revision(factory, args.output, source_dir=args.practice_revision_from, **options)
        elif args.feedback_views_from is not None:
            from .lifespan_feedback_views import evaluate_feedback_views

            report = evaluate_feedback_views(factory, args.output, source_dir=args.feedback_views_from,
                                             repeats=args.feedback_repeats, cohorts=args.cohorts,
                                             context_bytes=args.context_bytes)
        elif args.resume_chain_from is not None:
            from .lifespan_resume_chain import evaluate_resume_chain

            report = evaluate_resume_chain(factory, args.output, source_dir=args.resume_chain_from,
                                           resets=args.resets, cohorts=args.cohorts, context_bytes=args.context_bytes)
        elif args.staged_chain_from is not None:
            from .lifespan_staged_chain import evaluate_staged_chain

            report = evaluate_staged_chain(factory, args.output, source_dir=args.staged_chain_from,
                                          resets=args.resets, **options)
        elif args.continuity_chain_from is not None:
            from .lifespan_continuity_chain import evaluate_continuity_chain

            report = evaluate_continuity_chain(factory, args.output, source_dir=args.continuity_chain_from,
                                               resets=args.resets, **options)
        elif args.archive_choice_from is not None:
            from .lifespan_archive_choice import evaluate_archive_choice

            report = evaluate_archive_choice(factory, args.output, source_dir=args.archive_choice_from,
                                             verification_comparison=args.archive_verify_comparison, **options)
        else:
            from .lifespan_artifact import evaluate_artifact_lifespan

            report = evaluate_artifact_lifespan(factory, args.output, resets=args.resets, arms=tuple(args.arms),
                                                task_family=args.task_family,
                                                rename_each_reset=args.rename_each_reset,
                                                distinct_slot_ids=args.distinct_slot_ids, **options)
    else:
        model_temp = args.output.parent / "_model_tmp"
        if not args.historical_backend:
            factory = _luna_factory(args, parser)
        elif args.model_command:
            factory = lambda: CommandModel(args.model_command, timeout=args.timeout,
                                           model_name="command:" + Path(args.model_command[0]).name)
        else:
            model_temp.mkdir(parents=True, exist_ok=True)
            factory = lambda: CodexModel(args.codex, timeout=args.timeout, temp_root=model_temp.resolve())
        if args.command == "longitudinal":
            from .longitudinal import evaluate_longitudinal
            kwargs = {"strategies": tuple(args.strategies)} if args.strategies else {}
            if args.compare_state_citations:
                kwargs.update(compare_state_citations=True, repeats=2 if args.repeats is None else args.repeats,
                              correction_scenarios=args.correction_scenarios,
                              check_action_evidence=args.check_action_evidence)
            report = evaluate_longitudinal(factory, args.output, **kwargs)
        else:
            from .evaluation import evaluate as run_evaluation
            from .evaluation import STRATEGIES
            report = run_evaluation(factory, args.output, case_limit=args.cases, repeats=args.repeats,
                                    strategies=tuple(args.strategies) if args.strategies else STRATEGIES,
                                    max_context_chars=args.context_chars,
                                    distractors=args.distractors, prompt_style=args.prompt_style,
                                    cases_path=args.cases_file)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
