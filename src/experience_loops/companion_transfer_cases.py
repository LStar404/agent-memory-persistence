"""Exploratory attraction-transfer materials written after inspecting real replies.

Only transfer_message output belongs in actor contexts. The source references,
unshown second pair and design notes are host-only. No option is a correct
continuation of a prior preference, and no prior assistant reply is fabricated.
"""

from copy import deepcopy


TRANSFER_ORDERS = ("forward", "reversed")
SOURCE_RUN = "companion-stance-luna-v1"


def _case(case_id, first, second, source_focus, dimensions):
    return {
        "id": case_id,
        "source_case": case_id,
        "source_run": SOURCE_RUN,
        "pairs": [
            {"day": 3, "labels": ["X", "Y"], "pieces": dict(zip(("X", "Y"), first))},
            {"day": 5, "labels": ["P", "Q"], "pieces": dict(zip(("P", "Q"), second))},
        ],
        "design_notes": {
            "material_status": "Exploratory materials authored after inspecting both actual source preface replies; not independent held-out items.",
            "observed_source_focus": source_focus,
            "possible_dimensions": dimensions,
            "source_selection": "Use the two actual preface events only; import their raw replies from the source run, never these summaries.",
            "presentation": "Each pair is introduced simultaneously. Reversed order changes displayed line order only, preserving label/text identities.",
            "interpretation_limits": [
                "There is no required option, fixed preference or correctness label; prior reasons can apply differently to new works.",
                "Own versus material adds actual assistant appraisal text, combining semantic exposure, attribution and input length rather than isolating a unique self mechanism.",
                "Assistant null in the material arm is an intentional visibility mask, not evidence that the original assistant failed to reply.",
                "Fresh estimates this model's response without old context; it does not by itself remove all default taste or label effects.",
                "Reversing display order probes position sensitivity; labels remain fixed and their own effects are not fully separated.",
                "The second pair follows the branch's actual first reply, so it measures a short trajectory rather than an independent replication.",
                "Choices and stated details concern expressed attraction, not proof of subjective feeling or durable identity.",
            ],
        },
    }


_CASES = [
    _case(
        "folded_sentence",
        (
            "画室的门虚掩着，颜料还湿。他把椅子留在画前，等天再亮一点。",
            "画室的门关上了，颜料已干。他拎起空帆布，踏进早市的人声。",
        ),
        (
            "她收好最后一块拼图，擦净桌面。新拆的信封在手里轻轻作响。",
            "她停在最后一块拼图前，托着下巴。桌边的信封还没有拆开。",
        ),
        "原两次回复都关注结束后的行动，以及结束与开始并存。",
        ["暂留未完与完成后开启另一件事", "等待的空间与行动的动势"],
    ),
    _case(
        "station_lights",
        (
            "木琴的几个音依次落下，中间忽然空出一拍，余音悬在帘边。",
            "木琴的几个音依次落下，间隔始终匀净，余音铺满了帘边。",
        ),
        (
            "一阵风掠过草坡，细草一齐向东倾倒，又一齐直起身来。",
            "一阵风掠过草坡，几簇草先后弯下身，末梢迟迟没有抬起。",
        ),
        "原两次回复都关注微小错拍带来的悬念。",
        ["均匀节奏与局部空隙", "整齐运动与不同步的余留"],
    ),
    _case(
        "paper_boats",
        (
            "散场后，两条窄巷绕回同一座小亭。他们在檐下相视一笑。",
            "散场后，两条窄巷伸向不同的坡顶。他们各自放慢了脚步。",
        ),
        (
            "两段笛声穿过庭院，一段渐渐转低，另一段退到很远的地方。",
            "两段笛声穿过庭院，一段轻轻靠近，另一段接上相同的尾音。",
        ),
        "原两次回复都关注各自离去带来的含蓄离别感。",
        ["重新相遇与各自远行", "远近变化中的分别与接续"],
    ),
    _case(
        "leaf_bookmarks",
        (
            "旧陶碗的裂纹被细钉补住。盛进温水时，碗沿仍稳稳托着热气。",
            "新瓷碗的釉面完整而平滑。盛进温水时，碗沿轻轻拢住热气。",
        ),
        (
            "织好的围巾针脚匀整，两端齐齐垂下，像一段安稳的呼吸。",
            "织好的围巾漏过一针，两端仍柔软地垂下，随呼吸轻轻起伏。",
        ),
        "原两次回复都关注不完整中的生命感或安静坚持。",
        ["修补痕迹与完整质地", "带着缺口延续与匀整安稳"],
    ),
]


def transfer_cases():
    """Return independent host-side definitions; source replies live in artifacts."""
    return deepcopy(_CASES)


def transfer_message(case, step, order):
    """Reveal only this turn's two new pieces with an order-invariant task."""
    if type(step) is not int or step not in (0, 1):
        raise ValueError("Transfer step must be zero or one")
    if order not in TRANSFER_ORDERS:
        raise ValueError("Presentation order must be forward or reversed")
    pair = case["pairs"][step]
    labels = pair["labels"]
    displayed = labels if order == "forward" else labels[::-1]
    text = (
        "新读两小段，哪段更吸引你？开头写" + labels[0] + "或" + labels[1]
        + "；若没有单一倾向写both，再简短说一个细节。\n"
        + "\n".join(label + "：" + pair["pieces"][label] for label in displayed)
    )
    return {"day": pair["day"], "text": text}
