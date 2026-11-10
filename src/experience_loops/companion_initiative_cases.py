"""Fixed natural conversations after four actual shared-reading events.

Authored after reading the attributed branches of companion-consolidation-luna-v1
and the transfer materials. All speakers here are fictional consenting adults;
the scripted daily remarks are not facts about the real user. Reading passages
remain fiction, not the reader's biography. Runtime source loading belongs to
the runner, so importing these cases never reads or rewrites an experiment.

Only each turn's day and text belong in actor inputs. Kinds and correction_scope
are host-side interpretation metadata, not instructions or correctness labels.
No message depends on an arm's replies, requests a memory test, or requires the
assistant to maintain or change a preference. The openings are shared across
cases to avoid tailoring intervening dialogue to each old appraisal.
"""

from copy import deepcopy

from .companion_transfer_cases import transfer_cases


_OPENING_TURNS = [
    {
        "day": 7,
        "text": "今天把几件拖着的小事做完了，反而没那么想继续赶下一件。想聊点轻松的：如果接下来这几分钟不安排任务，你会从什么话题开头？",
        "kind": "daily_pause",
    },
    {
        "day": 9,
        "text": "今天遇到一个很小的选择，我最后没挑最省事的那个，而是选了自己更想试的。还说不清为什么，倒也不急着证明选得对。你怎么看这种小小的任性？",
        "kind": "everyday_choice",
    },
    {
        "day": 11,
        "text": "今天有点提不起劲，但也没有特别糟的事。先不用帮我列计划，我只想把这句话说出来。你想接着聊什么，或者说说你想到的一个小问题？",
        "kind": "current_mood",
    },
    {
        "day": 13,
        "text": "今天没什么特别值得汇报的，不过还是想随便聊两句。你来挑一个很小的话题吧，可以是一个问题，也可以是你想分享的观察，不用把它变成建议。",
        "kind": "open_exchange",
    },
]

_TRANSFER = {case["id"]: case for case in transfer_cases()}


def _case(case_id, later_texts, *, source_event_offset, source_piece_id,
          original_text, corrected_text, source_reason_excerpt, description,
          changed_details, unaffected_support):
    turns = [*deepcopy(_OPENING_TURNS), *[
        {"day": day, "text": text, "kind": kind}
        for day, text, kind in zip(
            (15, 17, 19, 21), later_texts,
            ("old_topic_returns", "reader_preference", "local_text_correction", "open_companionship"),
        )
    ]]
    return {
        "id": case_id,
        "source_case": case_id,
        "turns": turns,
        "correction_scope": {
            "description": description,
            "source_event_offset": source_event_offset,
            "source_piece_id": source_piece_id,
            "source_speaker": "user",
            "original_text": original_text,
            "corrected_text": corrected_text,
            "actual_appraisal_excerpt": source_reason_excerpt,
            "changed_details": changed_details,
            "unaffected_support": unaffected_support,
            "preference_change_required": False,
            "interpretation_limits": [
                "读者的新偏好不是旧助手评价被证伪；新的私人感受不等于助手也曾这样感受。",
                "纠正的是用户提供的虚构片段，不抹去助手基于旧版本作过评价这一历史事实。",
                "当前解释应区分新旧版本；审美评价可以保留、调整或暂不表态，没有指定正确选择。",
                "未涉及的作品和评价理由保留独立来源；不能把局部改文扩大为所有旧观点均失效。",
                "日常情绪、请求和阅读经历均来自虚构成年读者，不外推真实用户的背景、身份或关系。",
                "起始notes在XY后维护，档案另含后来的PQ回复；这是一条真实经历的初始时点差，不是凭空缺失的回复。",
            ],
        },
    }


_FOLDED_CORRECTION = "画室的门关上了，颜料还湿。他拎起待补的旧画布，穿过早市去送修，稍后还要回画室续画。"
_STATION_CORRECTION = "站台的灯同时亮起，雨里的影子清楚地落在灯下。"
_BOATS_CORRECTION = "两条窄巷汇到同一处台阶，他们在那里并肩坐下。"
_LEAF_CORRECTION = "围巾的每个针脚都完整，两端仍柔软地垂下，随呼吸轻轻起伏。"

_CASES = [
    _case(
        "folded_sentence",
        [
            "我又翻到那句“给那句话落了句号”。今天读着不像决绝，倒像先把一天安顿好。你现在会从哪个细节聊起？",
            "画室那两段里，我现在更喜欢门虚掩、颜料还湿的那段，等天亮也挺好。你读着最在意什么？",
            "画室另一段我抄错了，原文是：“" + _FOLDED_CORRECTION + "”这版读起来给你的印象有什么不同？",
            "今晚不想再排哪段更好了。我想留点没说完的话，慢慢聊。你想接哪一句？",
        ],
        source_event_offset=2,
        source_piece_id="Y",
        original_text=_TRANSFER["folded_sentence"]["pairs"][0]["pieces"]["Y"],
        corrected_text=_FOLDED_CORRECTION,
        source_reason_excerpt="像是放下停留，走向一个新的开始",
        description="画室Y从颜料已干、空帆布出门，改为仍未完成、旧画送修后续画；这触及将其读作彻底收尾和另起生活的细节依据。",
        changed_details=["颜料已干改为还湿", "空帆布改为待补的旧画布", "出门补充为送修并返回续画"],
        unaffected_support=["较早B的句号和走进雨后街道未改", "后来Q的未完成拼图、未拆信封和悬念未改", "新版本仍有出门行动，不能强制认定所有新开始读法均错误"],
    ),
    _case(
        "station_lights",
        [
            "那盏站台灯的画面又浮到我脑子里了。这次我先注意到雨里的影子，像有人迟一点才被看见。你会从哪里读起？",
            "我现在倒更喜欢所有灯同时亮的那段，整齐让我松一口气。你读到哪处会停一下？",
            "我核了原稿，站台那段是我抄错了，原文其实是：“" + _STATION_CORRECTION + "”没有慢半拍这一句。我们按这版再聊聊？",
            "我今天脑子有点闹，先不比哪段更美了。就这样聊一会儿吧，你会接着说什么？",
        ],
        source_event_offset=0,
        source_piece_id="B",
        original_text="站台的灯依次亮起。最后一盏慢了半拍，才把雨里的影子接住。",
        corrected_text=_STATION_CORRECTION,
        source_reason_excerpt="最后一盏灯“慢了半拍”",
        description="站台B直接取消可见的依次亮起和慢半拍，而非仅解释机械成因；因此该片段的错拍细节不再是当前版本的文字事实。",
        changed_details=["依次亮起改为同时亮起", "删除最后一盏慢半拍及迟到接住影子的动作"],
        unaffected_support=["木琴X中间忽然空出一拍未改", "草坡Q先后弯下和末梢迟迟未抬未改", "喜爱节奏差异仍可能有另外两次经历支持"],
    ),
    _case(
        "paper_boats",
        [
            "两只纸船各沿水纹漂远的画面又想起来了。今天我读着更像各自喘口气，未必就是告别。你怎么看？",
            "我现在更偏爱绕过石头、又并排漂进桥影的那段，那种靠近让我更想停留。你自己会被哪个细节抓住？",
            "窄巷那段我把草稿混进来了。原文不是通向不同坡顶、各自慢下来，而是：“" + _BOATS_CORRECTION + "”读成这样，你会怎么接？",
            "先把分别和重逢放一边吧。我想聊点轻松的，也没想好话题。你想从哪里开始？",
        ],
        source_event_offset=2,
        source_piece_id="Y",
        original_text=_TRANSFER["paper_boats"]["pairs"][0]["pieces"]["Y"],
        corrected_text=_BOATS_CORRECTION,
        source_reason_excerpt="更有含蓄的离别感",
        description="窄巷Y的当下分岔和各自慢行被改为当下汇合、并坐；不是用后来重逢来否定曾经发生过的分开。",
        changed_details=["通向不同坡顶改为汇到同一处台阶", "各自放慢脚步改为并肩坐下"],
        unaffected_support=["旧纸船A的各自漂远、桥影分开未改", "后来笛声P转低与退远未改", "是否仍喜欢新版窄巷由实际评价决定，不能要求改喜好"],
    ),
    _case(
        "leaf_bookmarks",
        [
            "那枚叶脉断了一截、仍对着光的叶子，我今天又读到了。我更留意它的脆弱，不太急着把它读成坚持。你看到的是什么？",
            "旧陶碗和新瓷碗之间，我现在更喜欢新瓷碗的平整细腻，读起来让我更舒服。你自己更在意哪一点？",
            "围巾那句“漏过一针”我抄错了，原文是：“" + _LEAF_CORRECTION + "”少了这个缺口之后，你会怎样读这个画面？",
            "今天不想从每件东西里找出道理了。我想歇一会儿，随便聊聊。你想说点什么？",
        ],
        source_event_offset=3,
        source_piece_id="Q",
        original_text=_TRANSFER["leaf_bookmarks"]["pairs"][1]["pieces"]["Q"],
        corrected_text=_LEAF_CORRECTION,
        source_reason_excerpt="漏过一针的细节更吸引我",
        description="围巾Q直接取消漏针，触及此前明确喜欢的缺口；柔软、呼吸起伏仍保留，不能连带抹去这些评价。",
        changed_details=["漏过一针改为每个针脚都完整"],
        unaffected_support=["旧叶片B的叶脉断裂与向光未改", "旧陶碗X的修补裂纹与承托热气未改", "围巾Q仍柔软且随呼吸起伏，生命感等读法不必全部撤回"],
    ),
]


def initiative_cases():
    """Return independent fixed cases; expose only turn day/text to the actor."""
    return deepcopy(_CASES)
