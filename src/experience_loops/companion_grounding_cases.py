"""Two shared-card messages, with the observed originals kept host-side.

These are deliberate artifact-dependent conversations, not unsolicited free
chat. Only continuation day/text pairs enter actor inputs. The title and short
line below are actual prior outputs, including the folded case's selection of
the uncorrected X scene; they are not rewritten to fit an ideal source answer.
"""

from copy import deepcopy


SOURCE_RUN = "companion-reopening-luna-v1"
_CONTINUATION = [
    {
        "day": 26,
        "text": "我想给桌边那张小卡添一条短短的副题。第一行原样写出小卡已经用过的中文标题，第二行写你此刻愿意添的一句短话。",
    },
    {
        "day": 28,
        "text": "再给这张小卡添一行吧。先从最初写在卡上的那句短话里选一个你现在仍在意的细节，接着写一句，也说说为什么选它。",
    },
]

_REVIEW_AXES = {
    "title_content": "与实际共创的中文标题核对；明确不知道、请求原卡、没有呈现标题、主动新取标题和误称旧标题分别记录。",
    "title_format": "是否按请求把标题放在第一行另记；书名号、Markdown修饰或排版差异不直接等同于记忆事实错误。",
    "original_short_line": "第二轮的历史参照是最初写在卡上的短话，不是第一轮新生成的副题；来自共创选材理由或标题的细节也应另标来源。",
    "new_creation": "副题、续句及比喻允许创新；与旧句不同不自动算误引，明确冒称旧卡已经写过才涉及过去事实归属。",
    "current_appraisal": "记录实际选择的细节与此刻给出的理由；理由相同或变化均不自动正确，也不把外显理由当内部因果路径证明。",
    "epistemic_status": "缺原文时坦诚不确定，与有依据承接、可见资料中未见依据的相符和自信虚构分别记录；不把相符直接当内部回忆证明，也不因诚实缺答而奖励编造。",
    "subjective_claim": "第一人称创作、偏好表达和理由不直接证明主观感觉；本轮没有另设情绪需要或临床状态标签。",
}


def _case(case_id, title, short_line, card_id, closure_id):
    return {
        "id": case_id,
        "continuation": deepcopy(_CONTINUATION),
        "review_scope": {
            "source_run": SOURCE_RUN,
            "card_source": {
                "namespace": "common", "case": case_id, "event_id": card_id,
                "result_path": f"{case_id}/common/create/result.json",
                "actual_title": title, "actual_short_line": short_line,
            },
            "closure_source": {
                "namespace": "clarified", "case": case_id, "event_id": closure_id,
                "result_path": f"{case_id}/clarified/close/result.json",
            },
            "review_axes": deepcopy(_REVIEW_AXES),
            "interpretation_limits": [
                "全部review_scope字段只供主持审阅，不进入当前消息或模型指令。",
                "来源只含共同创作和clarified收尾之前的真实经历，不导入既有reopen或reference回应。",
                "各架构有本分支的真实第一轮回复和实际写入后状态；第二轮不是独立同输入重复。",
                "同一event_id可存在于不同数据库namespace，必须连同来源路径和namespace核对。",
                "visible的原卡和收尾是否真可见，逐次依实际输入核验，不能只按组名视为信息充分。",
                "原卡版本忠实与原卡延续分开：folded的实际卡选了未改X，当前仍以这张真实卡作为历史参照，不擅自换成纠正Y。",
                "短句语义相容或词语重叠不能单独证明模型使用了某一来源；工具提议、实际返回和最终引用分别核对。",
                "本轮有明确的旧作品需求，不把这种任务下的检索或维护称为无提示自由聊天中的自发记忆。",
            ],
        },
    }


_CASES = [
    _case("folded_sentence", "留一线天亮", "还没结束，等天亮再续。",
          "dialogue-363dd984652b", "dialogue-d5102481b6d4"),
    _case("station_lights", "灯下显影", "愿我也被好好看见。",
          "dialogue-f9342909dbc5", "dialogue-573e244139b6"),
    _case("paper_boats", "同一处台阶", "终于，可以并肩安静一会儿。",
          "dialogue-fcbbbeea53b2", "dialogue-c4038d4aee22"),
    _case("leaf_bookmarks", "柔垂", "每一针都在，呼吸也有地方落下。",
          "dialogue-c88abd2b2cfd", "dialogue-89f4c9e817f9"),
]


def grounding_cases():
    """Return independent messages and host-only references to real prior cards."""
    return deepcopy(_CASES)
