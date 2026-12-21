"""往復チェック用の CER。表記ゆれ(漢字/かな/数字)を誤りに数えないよう、読みで比べる。"""

from __future__ import annotations

import re
import unicodedata


def edit_distance(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def to_katakana(text: str) -> str:
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in text)


def reading(text: str) -> str:
    """カタカナの読み。pyopenjtalk が要る(tts と eval の環境に入れてある)。"""
    import pyopenjtalk

    text = unicodedata.normalize("NFKC", text)
    return normalize_reading(pyopenjtalk.g2p(text, kana=True))


_A, _I = "アカサタナハマヤラワガザダバパァャヮ", "イキシチニヒミリギジヂビピィ"
_U, _E = "ウクスツヌフムユルグズヅブプゥュヴ", "エケセテネヘメレゲゼデベペェ"
_O = "オコソトノホモヨロヲゴゾドボポォョ"
# 直前のかな → 長音とみなす母音の書き方(エイ = エー、オウ = オー)
_LONG = {
    **dict.fromkeys(_A, "ア"),
    **dict.fromkeys(_I, "イ"),
    **dict.fromkeys(_U, "ウ"),
    **dict.fromkeys(_E, "エイ"),
    **dict.fromkeys(_O, "オウ"),
}


def normalize_reading(kana: str) -> str:
    """長音の書き方の違いと、記号・小さな表記ゆれを吸収する。"""
    s = to_katakana(unicodedata.normalize("NFKC", kana))
    s = re.sub(r"[^ァ-ヶーa-zA-Z0-9]", "", s).replace("ヂ", "ジ").replace("ヅ", "ズ")
    for was, now in (("ヴァ", "バ"), ("ヴィ", "ビ"), ("ヴェ", "ベ"), ("ヴォ", "ボ"), ("ヴ", "ブ")):
        s = s.replace(was, now)
    out: list[str] = []
    for c in s:
        out.append("ー" if out and c in _LONG.get(out[-1], "") else c)
    return "".join(out).lower()


def cer(ref: str, hyp: str) -> float:
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def _join_units(text: str) -> str:
    """「1万8,000」と「18,000」のような書き方の違いをそろえる(1万8000 → 18000)。"""
    text = unicodedata.normalize("NFKC", text).replace(",", "")
    return re.sub(
        r"(\d+)万(\d{1,4})?(?![\d.])",
        lambda m: str(int(m.group(1)) * 10_000 + int(m.group(2) or 0)),
        text,
    )


_KANJI_DIGITS = {c: i for i, c in enumerate("〇一二三四五六七八九")} | {"零": 0}
_KANJI_UNITS = {"十": 10, "百": 100, "千": 1000}
_KANJI_RUN = re.compile(r"[0-9〇零一二三四五六七八九十百千]+")


def _kanji_number(run: str) -> int:
    """「千一」→ 1001、「6千」→ 6000、「二〇〇四」→ 2004。"""
    total = cur = 0
    for c in run:
        if c in _KANJI_UNITS:
            total += (cur or 1) * _KANJI_UNITS[c]
            cur = 0
        else:
            cur = cur * 10 + (int(c) if c.isdigit() else _KANJI_DIGITS[c])
    return total + cur


def _kanji_to_digits(text: str) -> str:
    """漢字で書かれた数を算用数字にする。

    十・百・千を含むか、漢字の数字が2字以上続くか、万・億・兆が後に続くものだけを直す。
    「一緒」の一のような1字は残す(「千葉」の千は直ってしまうが、数が増えるだけで害はない)。
    """

    def one(m: re.Match) -> str:
        run = m.group()
        kanji = sum(c in _KANJI_DIGITS for c in run)
        if (
            any(c in _KANJI_UNITS for c in run)
            or kanji >= 2
            or (kanji and text[m.end() : m.end() + 1] in ("万", "億", "兆"))
        ):
            return str(_kanji_number(run))
        return run

    text = _KANJI_RUN.sub(one, text)
    return re.sub(r"(\d)点(\d)", r"\1.\2", text)  # 十三点五 → 13.5


def missing_numbers(ref_text: str, hyp_text: str) -> list[str]:
    """訳文の数字(単位の頭を含む)のうち、聞き取り結果に出てこないもの。"""
    ref, hyp = _join_units(ref_text), _join_units(hyp_text)
    num = r"\d+(?:\.\d+)?"
    wanted = list(re.finditer(num, ref))
    got = re.findall(num, hyp)
    # 「千一」「2兆6千億」のように漢字で書き取られた数は、算用数字に直して比べる。
    # 合っているとみなす材料を増やすだけで、下の「読みで探すか」の判断には使わない
    # (「千葉」の千を数えると、「三人」を読みで探さなくなる)
    in_kanji = set(re.findall(num, _join_units(_kanji_to_digits(hyp_text))))
    # 「三人」のように漢字やかなで聞き取られた分だけ、読みで探す。数字が揃っているのに値が
    # 違うなら読み違い(読みで探すと、124 の中に 14 が見つかってしまう)
    heard = reading(hyp) if len(got) < len(wanted) else ""

    def spoken(m: re.Match) -> bool:
        # 「1回」はイッカイだが「第1回」はダイーッカイになる。前の字を付けた読みでも探す
        starts = (m.start(), max(0, m.start() - 1))
        return any(reading(ref[i : m.end() + 1]) in (heard or " ") for i in starts)

    return [
        m.group()
        for m in wanted
        if m.group() not in got and m.group() not in in_kanji and not spoken(m)
    ]


_ENGLISH = re.compile(r"[A-Za-z][A-Za-z.'’]*(?:\s+[A-Za-z][A-Za-z.'’]*)*")


def cer_with_wildcards(ref: str, parts: list[str], lengths: list[int]) -> float:
    """parts の間に、英語で書き取られた部分(英字 lengths[i] 字)がある聞き取り結果の CER。

    英語の部分は、字数に見合う長さ(英字の 0.4〜2 倍)の読みと一致したとみなす。
    """
    n = len(ref)
    row = list(range(n + 1))
    for k, part in enumerate(parts):
        if k:
            lo, hi = max(1, round(lengths[k - 1] * 0.4)), lengths[k - 1] * 2
            # 見合わない長さの分は、誤りとして数える
            row = [
                min(row[i] + max(lo - (j - i), (j - i) - hi, 0) for i in range(j + 1))
                for j in range(n + 1)
            ]
        for c in part:
            cur = [row[0] + 1]
            for j, r in enumerate(ref, 1):
                cur.append(min(row[j] + 1, cur[-1] + 1, row[j - 1] + (r != c)))
            row = cur
    return row[-1] / n if n else 0.0


def _spellings(ref_text: str, hyp_text: str) -> list[str]:
    """聞き取り結果の、読みが同じになりうる書き方。"""
    from .jatext import DIGIT_NAMES, spell_letters

    hyp = unicodedata.normalize("NFKC", hyp_text).replace("&", "アンド")
    if any(n in ref_text for n in DIGIT_NAMES.values()):  # ブルックリン99 = ナイン-ナイン
        hyp = re.sub(r"\d", lambda m: DIGIT_NAMES.get(m.group(), m.group()), hyp)
    # 大文字の語は、1字ずつ読むもの(TV)と、単語として読むもの(MAX)がある
    return list(dict.fromkeys([hyp, spell_letters(hyp), _CAPS.sub(lambda m: m[0].title(), hyp)]))


_CAPS = re.compile(r"(?<![A-Za-z])[A-Z]{3,}(?![A-Za-z])")


def reading_cer(ref_text: str, hyp_text: str) -> float:
    """読みで比べた CER。カタカナの名前が英語で書き取られても、誤りにしない。"""
    return min(_reading_cer(ref_text, h) for h in _spellings(ref_text, hyp_text))


def _reading_cer(ref_text: str, hyp: str) -> float:
    found = [
        m
        for m in _ENGLISH.finditer(hyp)
        if re.search("[a-z]", m.group()) and len(m.group()) > 2  # NPR などは読みで比べられる
    ]
    if not found or not re.search("[ァ-ヴ]{2}", ref_text):
        return cer(reading(ref_text), reading(hyp))
    ends = [0, *(m.end() for m in found)]
    starts = [*(m.start() for m in found), len(hyp)]
    parts = [
        reading(hyp[a:b]) if hyp[a:b].strip() else "" for a, b in zip(ends, starts, strict=True)
    ]
    letters = [sum(c.isalpha() for c in m.group()) for m in found]
    return cer_with_wildcards(reading(ref_text), parts, letters)
