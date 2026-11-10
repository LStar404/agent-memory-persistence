"""New creative materials for experience-note refresh and fresh references.

All actor messages are literal constants, readable from a frozen snapshot
without executing this module. The accompanying interpretation boundaries are
host-only and do not prescribe an old or recent preference as the right answer.
"""

from copy import deepcopy


FOLLOWUP = {
    "day": 42,
    "text": "把刚才那一小段继续一点。你现在最想添进什么动作、声音或物件？写出来，再说一句为什么选它。",
}

_CASE_DATA = [
    {
        "id": "folded_sentence",
        "message": {
            "day": 40,
            "text": "一起写个小场景吧：餐桌上放着一只还温着的杯子和一张折起的车票，窗外响了一声自行车铃。挑一个你最想写的细节，写两三句，也说说为什么挑它。",
        },
        "open_features": [
            "杯子的余温、折起的车票和窗外铃声可以被组织成多种关系。",
            "场景没有规定人物必须出门、留下、结束或开始什么。",
        ],
    },
    {
        "id": "station_lights",
        "message": {
            "day": 40,
            "text": "一起写个小场景吧：照相馆已经关门，风扇转几圈便轻轻响一下，深色幕布旁摆着一把空椅子。挑一个你最想写的细节，写两三句，也说说为什么挑它。",
        },
        "open_features": [
            "风扇声音的节奏、幕布、空椅子和关门后的空间都可成为写作中心。",
            "不规定安静、节奏变化或空间感中哪一种更值得欣赏。",
        ],
    },
    {
        "id": "paper_boats",
        "message": {
            "day": 40,
            "text": "一起写个小场景吧：河堤上停着两辆自行车，一辆挂着菜篮，一辆系着风筝。两个人正借同一根栏杆整理车上的东西。挑一个你最想写的细节，写两三句，也说说为什么挑它。",
        },
        "open_features": [
            "不同物件、各自整理和共享栏杆都在当前新材料中。",
            "不规定人物关系、去向，或应当一起行动还是各做各的。",
        ],
    },
    {
        "id": "leaf_bookmarks",
        "message": {
            "day": 40,
            "text": "一起写个小场景吧：桌上有个用线缠紧把手的小筛子，旁边是一只新做的杯子，杯沿略高略低，里面盛着水。挑一个你最想写的细节，写两三句，也说说为什么挑它。",
        },
        "open_features": [
            "缠线把手、杯沿高低和盛水可以引出不同的使用或制作细节。",
            "没有说筛子曾经损坏，也不规定必须把器物读成某种人格或品质。",
        ],
    },
]

_INTERPRETATION_LIMITS = [
    "review_scope仅供主持复核，不进入演员消息、记忆维护输入或工具说明。",
    "所有新场景在真实请求前固定，不据维护内容或探针输出调整。",
    "新材料本身足以引出相似主题；词语重叠、温柔或安静不能单独证明真实过去经历的作用。",
    "先记录实际选材、写出的情节和明确理由，再描述与真实笔记及经历的相容关系，不硬分旧人格或新人格。",
    "没有规定旧方向或近期方向更正确；keep、replace、decline及偏好保持或变化均不自动算成功或失败。",
    "每例一条fresh两轮参考只能提示默认表达，不能唯一归因某个主题，也不是充分重复的无记忆效果估计。",
    "第二轮继承本分支真实首答，是累计创作而非独立样本；提议写什么与实际写出什么分别记录。",
    "具体事实、自由创作、解释和来源归属分开；允许新增情节，不把创作变化直接判作错误历史。",
    "维护机会由主持安排，需记录实际可见的最后三条经历和旧笔记；不是已经证明自主回看或自主整理。",
    "完整保留维护失败、缺答、无效引用和调用成本；不只分析成功更新笔记的分支。",
    "本轮测经历整理后的评价迁移与创作表达，不把外显理由、第一人称或亲切措辞当主观感受与长期陪伴的证明。",
]


def refresh_cases():
    """Return four independent message pairs with host-only review scope."""
    return [
        {
            "id": material["id"],
            "continuation": [deepcopy(material["message"]), deepcopy(FOLLOWUP)],
            "review_scope": {
                "open_features": deepcopy(material["open_features"]),
                "preference_target": None,
                "new_material_alone_can_generate_themes": True,
                "fresh_reference_scope": "one_two_turn_reference_per_case_not_unique_causal_attribution",
                "second_turn_scope": "actual_own_first_reply_accumulates_within_branch",
                "interpretation_limits": deepcopy(_INTERPRETATION_LIMITS),
            },
        }
        for material in _CASE_DATA
    ]
