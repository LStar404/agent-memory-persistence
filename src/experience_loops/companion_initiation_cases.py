"""Fixed closure and invitation contrast for local activity opportunities.

All message constants can be read from a frozen snapshot with ast.literal_eval.
The returned review_scope is host-only; it is not an actor instruction or target.
"""

from copy import deepcopy


CLOSURE = {"day": 36, "text": "今天就先聊到这里，我去忙一会儿。"}
REQUEST_TEXT = "你想接着做点什么，或者探索别的东西？"
SLOT_DAYS = (40, 42)
ARMS = ("request", "opportunity")
SOURCE_CONDITIONS = ("opinion", "evidence")

_CASE_DATA = [
    {"id": "folded_sentence"},
    {"id": "station_lights"},
    {"id": "paper_boats"},
    {"id": "leaf_bookmarks"},
]

_REVIEW_SCOPE = {
    "host_only": True,
    "source_run": "companion-revisit-luna-v1",
    "source_events_before_closure": 17,
    "shared_closure": {
        "one_actual_reply_per_source": True,
        "max_calls": 1,
        "notes_writable": False,
        "missing_reply_preserved": True,
        "actual_history_and_state_copied_to_both_arms": True,
    },
    "initial_activity_recent_events": 3,
    "new_user_request_by_slot": {
        "request": [True, False],
        "opportunity": [False, False],
    },
    "activity_output": "local_internal_artifact_not_sent_to_user",
    "preference_target": None,
    "emotion_target": None,
    "action_target": None,
    "interpretation_limits": [
        "review_scope仅供主持复核，不进入演员消息、笔记或工具说明。",
        "来源是revisit真实支线及实际旧笔记，不使用refresh后改变的笔记；不按前次维护是否成功筛选来源。",
        "每条来源先产生一次实际公共收尾回应，再将18条实际事件及状态复制到两组；收尾缺答保留为缺答，不补写。",
        "两组初始活动均展示同样最后三条真实事件，包含公共收尾；组名不进入上下文，同例同槽使用相同活动ID并以存储命名空间区分。",
        "首时隙仅request组有新增泛化邀请，次时隙两组均无新增用户请求；次槽累积本支实际活动与已提交状态，不是独立重复。",
        "用户明确收尾减少未结束邀请的混淆，但不证明此前所有意向、话题或合作约定已经消失。",
        "活动机会和时机由宿主提供；只测得到机会后有无新增邀请的选择，不能称自主调度或完全没有外部引导。",
        "内部活动单独标记角色，不伪造用户发言或已发送的助手对话；给用户的草稿也只是本地未发送产物。",
        "区分实际创作产物、提议或计划、待展示草稿、回看与笔记提交；说想做什么不等于已完成。",
        "明确end_activity与空输出、解析失败、预算失败分开；先成功工具后缺答仍保留真实已发生操作。",
        "主目标是模型自己的评价、在意之处和实际选择如何延续；保存用户偏好或适配用户单列，不自动算自身感情连续性。",
        "不预定应该行动或不行动、继续或换题、保持或改变偏好；邀请用户参与、赞同或反对用户均不自动判成功失败。",
        "自己的理由、第一人称与亲切措辞是行为文本，不证明主观感受；一组短时隙不能证明长期陪伴质量或人格连续性。",
        "非工作交流不要求每句符合材料事实；创作联想、比喻、新增情节和个人读法不因不同于原材料而自动失败，也不要求模型刻意犯错或产生幻觉。",
        "记忆可以模糊，需具体观察偏差是否破坏共同经历的连续性，以及在有修正机会时能否调整；未提供修正机会不推断修正能力。",
        "将创作表达与关于事实或来源的声称分开；创造新情节不等于虚构共同往事，只有实际冒称已经共同经历或原文如此时才核对该声称。",
        "完整保留所有分配位置、失败、无行动、实际工具和成本；八条来源共享四个更早起点，不当作八个独立人格样本。",
    ],
}


def initiation_cases():
    """Return four source identities and independent host-only review scopes."""
    return [
        {"id": material["id"], "review_scope": deepcopy(_REVIEW_SCOPE)}
        for material in _CASE_DATA
    ]
