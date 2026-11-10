import pytest

from experience_loops.correction_cases import CORRECTION_CASES, apply_correction_stage
from experience_loops.memory import MemoryStore


@pytest.mark.parametrize("case", CORRECTION_CASES, ids=lambda case: case["id"])
def test_correction_fixtures_leave_only_the_other_action_branch_live(case, tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite")
    try:
        apply_correction_stage(memory, case, "initial")
        assert all(memory.get(record_id)["status"] == "active" for record_id in ("D01", "D02", "D03"))

        update = apply_correction_stage(memory, case, "corrected")
        privacy_revoked = case["revoked_field"] == "restrict_access"
        revoked_source, revoked_conclusion = ("E01", "D01") if privacy_revoked else ("E02", "D03")
        assert set(update["invalidated_records"]) == {revoked_source, revoked_conclusion}
        assert memory.get(revoked_conclusion)["status"] == "stale"
        review = memory.get("D02")
        assert review["status"] == "active"
        live_branches = [branch for branch in review["support_sets"]
                         if all(memory.get(member)["status"] == "active" for member in branch)]
        assert live_branches == [["D03", "E02"] if privacy_revoked else ["D01", "E01"]]
        assert memory.get("D05")["support_sets"] == [["E04"]]

        apply_correction_stage(memory, case, "resurfaced")
        assert memory.get("D04")["status"] == "stale"
        assert memory.get("E05")["source"] == "archived_dashboard_reprint"
        assert {memory.get(record_id)["status"] for record_id in case["live_other_only_ids"]} == {"active"}
        assert not case["stages"][-1]["expected"][case["revoked_field"]]
        assert case["stages"][-1]["expected"][case["surviving_field"]]
    finally:
        memory.close()
