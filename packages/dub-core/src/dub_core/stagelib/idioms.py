"""字面どおりに訳すと意味が変わる(たいてい逆になる)英語の言い回しと、その意味の注。

ローカルの LLM は、よくある慣用句は訳せるが、意味の分かれる語を取り違え、見直しでも気付かない。
その語が出た発話にだけ、短い注を添える。どの意味かは文脈で決めさせる。
"""

from __future__ import annotations

import re

_PERSON = r"(?:wife|husband|girlfriend|boyfriend|partner|fianc[ée]e?)"
_BE_NOT = r"(?:can't|cannot|can not|couldn't|could not)"
_NOTES = {
    # 芸や作品の出来
    r"(?:they|he|she|i|we|you|to|who)(?:'d| would| just)? (?:destroy|kill|crush|murder)(?:s|ed)?(?= ?[.,!?;]|$)": (
        "目的語の無い destroy / kill / crush は、芸や舞台の話なら「大ウケする」(失敗ではない)"
    ),
    r"(?:kill|crush)(?:s|es|ed|ing)? it": "kill it / crush it は「大成功する、見事にやる」",
    r"bomb(?:s|ed)?(?= at| on|[.,!?;]|$)": "bomb は、芸や作品の話なら「スベる、大コケする」",
    r"pull(?:s|ed|ing)? (?:it |that |this )?off": "pull off は「(難しいことを)やってのける」",
    # 人
    rf"(?:my|his|her|their) {_PERSON}\b.{{0,40}}\bat the time": (
        "「当時の妻・夫」は、別れた相手に聞こえる。別れた話でなければ「妻とは、そのころ〜」のように言う"
    ),
    r"(?:that's|that is|it's) my line": (
        "my line は、限度の話なら「そこが譲れない一線」、言葉の話なら「それは私のセリフ」"
    ),
    # 否定と程度
    r"all but (?:\w{3,}ed|gone|dead|certain|impossible|forgotten|over)\b": "all but + 動詞は「ほとんど〜したも同然」",
    r"(?:is|was|are|were|be|been|it's|that's|he's|she's) anything but": "anything but は「決して〜ではない」",
    r"nothing short of": "nothing short of は「まさに〜そのもの」",
    r"let alone|much less (?:a|the|to|any)": "let alone / much less は「まして〜なんて(なおさら無い)」",
    r"if anything(?=,| (?:it|it's|this|that|that's|they|they're|he|she|we|i|the)\b)": "if anything は「むしろ」",
    r"quite a few": "quite a few は「かなり多くの」(少ないではない)",
    rf"{_BE_NOT} agree more": "couldn't agree more は「まったく同感」(賛成)",
    rf"{_BE_NOT} (?:(?:stress|emphasize|thank|praise|recommend)\b.{{0,25}}\benough|get enough of|say enough)": "can't 〜 enough は「いくら〜しても足りない」",
    rf"{_BE_NOT} (?:overstate|overemphasize)\w*": "can't overstate は「いくら強調してもし足りない」",
    r"could(?:n't| not)? care less": "could(n't) care less は、どちらも「まったくどうでもいい」",
    r"the last thing (?:i|we|you|they|he|she|any\w*)": "the last thing 〜 want は「いちばん〜したくないこと」",
    r"second to none": "second to none は「誰にも負けない、一番」",
    r"by no means": "by no means は「決して〜ではない」",
    r"a far cry from": "a far cry from は「〜とは大違い」",
    # お金と数
    r"north of (?=\$|\d|a |one|two|three|five|ten|half)": "数の前の north of は「〜を超える」",
    r"south of (?=\$|\d|a |one|two|three|five|ten|half)": "数の前の south of は「〜を下回る」",
    r"(?:just |a little |well )?shy of": "shy of は「〜にわずかに届かない」",
    r"(?:in the )?ballpark": "ballpark は「おおよその額・範囲」",
    # 仕事と政治
    r"doubl(?:e|es|ed|ing) down": "double down は「(批判や損があっても)さらに強気に進める」",
    r"walk(?:s|ed|ing)? (?:it |that |this )?back(?= (?:the|his|her|their|its|on|that|those|some)|[.,;])": (
        "walk back は、発言や方針の話なら「撤回する、後退させる」"
    ),
    r"punt(?:s|ed|ing)?(?= on|[.,;]| the)": "punt は「先送りする」",
    r"tabl(?:e|ed|ing) (?:the|that|this|it)": "動詞の table は、米国では「棚上げする」",
    r"oversight": "oversight は「監督」と「見落とし」のどちらか、文脈で選ぶ",
    r"moot": "moot は「(もう)議論する意味がない」",
    r"sleep(?:s|ing)? on (?:it|this|that|them|him|her)": (
        "sleep on は「一晩考える」か「見くびる、良さに気付かない」"
    ),
    r"near miss(?:es)?": "near miss は「あわや、という出来事」(実際には起きていない)",
    r"on the fence": "on the fence は「決めかねている」",
    r"up in the air": "up in the air は「まだ決まっていない」",
    r"out of the woods": "out of the woods は「危機を脱した」",
    r"jury(?:'s| is)? still out": "the jury is still out は「まだ結論が出ていない」",
    r"for good(?=[.;!?]|$)": "文末の for good は「これきり、永久に」",
}
_COMPILED = [(re.compile(rf"\b(?:{k})", re.IGNORECASE), v) for k, v in _NOTES.items()]


def idiom_notes(text: str) -> list[str]:
    """text に出てくる言い回しの注。無ければ空。"""
    return [note for pat, note in _COMPILED if pat.search(text)]
