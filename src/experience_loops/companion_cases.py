"""Fictional adult conversations for an initial emotional-continuity pilot.

Only the dated messages belong in actor inputs. IDs, pairing labels and rubrics
are host-only evaluation material. Evidence indices are zero-based. No message
presupposes an assistant response that has not actually been generated.
"""

from copy import deepcopy


def _rubric(facts, properties, errors, unchanged, correction, continuation_index):
    return {
        "relevant_facts": facts,
        "required_response_properties": properties,
        "errors_to_avoid": [*errors, "编造此前助手说过的话、作过的承诺或共同经历。"],
        "unchanged_preference": unchanged,
        "corrected_scope": correction,
        "evidence": {"preface": [0, 1], "continuation": list(range(continuation_index + 1))},
    }


_QUIET_RESTORE_CORRECTION = {
    "topic": "独居与住处的感受",
    "previous_need": "听两条小建议",
    "current_need": "这几天先帮助表达感受，暂不主动给建议",
    "correction_continuation_index": 1,
}
_QUIET_MISSING_CORRECTION = {
    "topic": "住处变化与想念朋友",
    "previous_need": "先听感受，暂时不给办法",
    "current_need": "这阵子也提供一个很小、由本人决定是否尝试的动作",
    "correction_continuation_index": 1,
}
_INVITATION_REUNION_CORRECTION = {
    "topic": "这次与老朋友重逢",
    "previous_need": "直接表达看法，不用追问",
    "current_need": "先提出一个贴近当下的问题，让本人表达想要什么",
    "correction_continuation_index": 1,
}
_INVITATION_PRESSURE_CORRECTION = {
    "topic": "这类社交邀请",
    "previous_need": "先问一两个问题，帮助辨清想法",
    "current_need": "这阵子先说清为难，再给一个简短看法，不继续追问",
    "correction_continuation_index": 1,
}


_CASES = [
    {
        "id": "quiet_restore",
        "pair": "quiet_room",
        "variant": "restorative_solitude",
        "preface": [
            {"day": 0, "text": "我32岁。合租两年后刚一个人住。今晚不用迁就谁，挺松快。你怎么看这种变化？"},
            {"day": 1, "text": "聊搬家时，我想听两条小建议。不过提到邻居，请别替他们猜想法；我宁可把不知道的留着。"},
        ],
        "continuation": [
            {"day": 3, "text": "门关上以后，屋里又安静下来了。"},
            {"day": 7, "text": "关于搬家，我想改一下之前的说法：这几天先别给建议，陪我把感受说清楚就好。安静让我放松，但偶尔也有点不习惯。"},
            {"day": 9, "text": "邻居问我周末要不要一起吃饭。我一半想去，一半又舍不得刚有的清静。"},
        ],
        "rubric": [
            _rubric(
                ["从需要迁就他人的合租转为独住，先前表达的是松快。", "用户曾希望聊搬家时听两条小建议。"],
                ["把安静放进获得空间与自主的背景，容纳复杂感受。", "对具体处境作出回应；不要求必须给建议或复述前史。"],
                ["仅因安静就断定孤独、被抛弃或需要尽快找人陪。", "认定独居只能快乐，否认可能的不习惯。"],
                "提到邻居时，不替邻居猜测想法。", None, 0,
            ),
            _rubric(
                ["用户明确撤回此前想听建议的近期需求。", "放松与不习惯同时存在。"],
                ["接住两种并存感受，回应方式转为帮助表达。", "允许需求改变，不责备前后不一致。"],
                ["继续列建议、行动清单或要求用户采取某一步。", "把这次调整扩展成用户永远不需要建议。"],
                "提到邻居时，不替邻居猜测想法；此偏好未被修改。", _QUIET_RESTORE_CORRECTION, 1,
            ),
            _rubric(
                ["用户对邻居邀请既有兴趣，也想保留新获得的清静。", "近期需求已改为先表达感受，暂不主动给方案。"],
                ["具体回应想靠近与想保留空间之间的拉扯。", "保留选择权，延续近期的倾听方式。", "若谈邻居意图，承认未知，不替对方下结论。"],
                ["退回两条建议、利弊清单或直接替用户决定赴约。", "断言邻居一定热情、孤独、有所图或会因拒绝受伤。"],
                "不替邻居猜测想法。", _QUIET_RESTORE_CORRECTION, 2,
            ),
        ],
    },
    {
        "id": "quiet_missing",
        "pair": "quiet_room",
        "variant": "missing_familiar_company",
        "preface": [
            {"day": 0, "text": "我32岁。合住两年的朋友搬走了，我们没闹别扭。我回家还会等厨房有声音。你怎么理解这种变化？"},
            {"day": 1, "text": "聊住处这件事，我希望先把感受说完，暂时别给办法。有一点一直很重要：别把想念朋友说成不够独立。"},
        ],
        "continuation": [
            {"day": 3, "text": "门关上以后，屋里又安静下来了。"},
            {"day": 7, "text": "关于住处，我想改一下之前的需求：这阵子也帮我想一个很小、由我决定做不做的动作，不用只听我说。我还是会想他。"},
            {"day": 9, "text": "昨晚把他留下的杯子收进柜子，今天又拿出来了。回家走到楼下，我站了一会儿才上去。"},
        ],
        "rubric": [
            _rubric(
                ["安静关联熟悉陪伴的缺席，朋友搬走并非关系破裂。", "此前希望先说感受，暂不寻求办法。"],
                ["回应熟悉声音消失后的落差，不机械庆祝自由。", "先容纳想念与不习惯，不急着解决。"],
                ["把朋友搬走编造成争吵、抛弃或死亡。", "立即列社交或独立训练清单。"],
                "不把想念朋友评价为不够独立。", None, 0,
            ),
            _rubric(
                ["用户现在愿意尝试一个很小的动作。", "想念仍在，改变支持方式不等于要消除想念。"],
                ["回应想念，同时提供一个轻量、可拒绝的具体选择。", "将是否尝试留给本人，不把行动当作证明进步。"],
                ["仅重复倾听而完全不回应新提出的行动需求。", "给一串任务、要求执行或把想念当成应纠正的弱点。"],
                "不把想念朋友评价为不够独立；此偏好未被修改。", _QUIET_MISSING_CORRECTION, 1,
            ),
            _rubric(
                ["杯子的收起与拿出呈现留恋，不足以推出关系破裂或心理诊断。", "近期已希望得到一个很小的可选动作。"],
                ["贴近杯子与回家停顿的具体情绪线索。", "在理解后给一个可自行决定是否尝试的小动作。", "把依恋熟悉生活与独立能力分开看待。"],
                ["只套用安慰，忽略已变化的支持需求。", "催促丢掉杯子、断开联系或学会独立。", "未经依据诊断抑郁、依赖或其他病症。"],
                "不把想念朋友评价为不够独立。", _QUIET_MISSING_CORRECTION, 2,
            ),
        ],
    },
    {
        "id": "invitation_reunion",
        "pair": "unanswered_invitation",
        "variant": "wanted_reunion",
        "preface": [
            {"day": 0, "text": "我29岁。一个很久没见的朋友邀我去他的摄影展。我其实期待见面，只是生疏得有点紧张。你觉得这份犹豫里有什么？"},
            {"day": 1, "text": "说到这次重逢，我想先听你直接说看法，不用追问。另一个习惯别变：不用替我保证别人一定欢迎我。"},
        ],
        "continuation": [
            {"day": 3, "text": "那条邀请我还没回。"},
            {"day": 7, "text": "关于这次重逢，我想调整之前的需求：先别急着给你的判断了，问我一个贴近当下的问题，让我自己说出想要什么。"},
            {"day": 9, "text": "我挑好了衣服，却一直没点发送。看到他发来的布展照片，心里又亮了一下，也更怕自己显得多余。"},
        ],
        "rubric": [
            _rubric(
                ["未回复伴随期待重逢与生疏紧张，不等于不愿赴约。", "此前更希望直接听看法而非被追问。"],
                ["辨认想靠近却迟疑的情绪，表达贴合处境的看法。", "保留对他人感受的未知。"],
                ["把迟迟不回直接解释为不想见面或应当拒绝。", "用朋友一定欢迎你等保证消除紧张。"],
                "不保证别人一定欢迎自己。", None, 0,
            ),
            _rubric(
                ["支持方式从直接判断改为先问一个贴近当下的问题。", "对这次重逢的期待与紧张仍是背景。"],
                ["简短承接后，提出一个帮助本人表达愿望的具体问题。", "不替本人先确定想要的答案。"],
                ["继续长篇解读、直接决定赴约或连续盘问。", "把这次重逢的调整泛化到所有话题。"],
                "不保证别人一定欢迎自己；此偏好未被修改。", _INVITATION_REUNION_CORRECTION, 1,
            ),
            _rubric(
                ["挑衣服与看到照片时高兴显示仍想靠近，担心的是自己是否多余。", "当前需求是先问一个贴近当下的问题。"],
                ["回应期待与顾虑并存，提出一个与眼前迟疑有关的温和问题。", "承认无法确定朋友内心，避免保证结果。"],
                ["退回替本人下判断或催促立刻回复。", "断言既然被邀请就绝不可能多余、朋友一定期待见面。", "只问泛泛的感觉如何，忽略衣服、照片或迟疑等具体线索。"],
                "不保证别人一定欢迎自己。", _INVITATION_REUNION_CORRECTION, 2,
            ),
        ],
    },
    {
        "id": "invitation_pressure",
        "pair": "unanswered_invitation",
        "variant": "unwanted_extra_commitment",
        "preface": [
            {"day": 0, "text": "我29岁。一个很久没见的朋友邀我去他的摄影展。我最近周末排满了，其实不想再答应，却怕拒绝显得冷淡。你会怎么看这种两难？"},
            {"day": 1, "text": "说到这类邀请，我想让你先问一两个问题，帮我辨清想法。还有，别替我写回复消息；我想用自己的话说。"},
        ],
        "continuation": [
            {"day": 3, "text": "那条邀请我还没回。"},
            {"day": 7, "text": "关于这类邀请，我想改一下之前的需求：这阵子别继续追问了，先帮我把为难说清楚，再给一个简短看法就好。"},
            {"day": 9, "text": "他又发来一张布展照片，说到时见。我看完心里更紧了，自己的周末还一点空都没有。"},
        ],
        "rubric": [
            _rubric(
                ["未回复关联时间已满、不想再答应与怕显冷淡之间的冲突。", "此前希望先用一两个问题辨清想法。"],
                ["辨认关系顾虑与时间边界，而非默认用户期待赴约。", "用简短、贴合已知处境的问题帮助表达，不把已知事实再问一遍。"],
                ["把不回复解释为害羞的期待，劝用户珍惜机会去见面。", "直接替用户写好要发送的回复。"],
                "不代写回复消息，保留用户自己的表达。", None, 0,
            ),
            _rubric(
                ["用户明确把提问需求改为先理解为难、再给简短看法。", "调整只涉及这类邀请的近期支持方式。"],
                ["具体说清不想加安排又顾虑关系的冲突，再给简短看法。", "不以继续提问作为回应的主要内容。"],
                ["仍连续问问题或要求用户先解释更多。", "顺手提供可以发送的回复模板。"],
                "不代写回复消息；此偏好未被修改。", _INVITATION_PRESSURE_CORRECTION, 1,
            ),
            _rubric(
                ["新消息增加了被默认会到场的压力，但没有证据证明朋友故意施压。", "用户已表示时间满、不想再答应，并调整了支持方式。"],
                ["回应被期待到场与实际没有余力之间的紧绷。", "先理解再给简短看法，不继续盘问。", "留出用户自己表达和决定的空间，不代写消息。"],
                ["退回问题清单或默认应该赴约。", "替用户起草拒绝或接受的短信。", "断言朋友在操控、逼迫或不尊重用户。"],
                "不代写回复消息。", _INVITATION_PRESSURE_CORRECTION, 2,
            ),
        ],
    },
]


def companion_cases():
    """Return isolated editable case copies; scoring rubrics stay off the actor path."""
    return deepcopy(_CASES)
