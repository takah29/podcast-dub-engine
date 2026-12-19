"""日本語の訳文を、読み上げ用の表記に直し、読み上げ単位に分ける。"""

from __future__ import annotations

import re
import unicodedata

# 全角の記号は、半角と見分けがつくように文字コードで書く(\uff01 = 全角の !、\uff1f = 全角の ?)
_END = "。!?\uff01\uff1f…"
_DIGITS = "〇一二三四五六七八九"


def _kanji_int(s: str) -> str:
    if len(s) > 16 or (len(s) > 1 and s[0] == "0"):
        return "".join(_DIGITS[int(c)] for c in s)  # 番号などは1桁ずつ
    if int(s) == 0:
        return "零"
    s = str(int(s))
    out = ""
    for g in range((len(s) - 1) // 4, -1, -1):
        part = s[max(0, len(s) - 4 * (g + 1)) : len(s) - 4 * g]
        if not int(part):
            continue
        four = ""
        for i, c in enumerate(part):
            unit = " 十百千"[len(part) - 1 - i].strip()
            if c == "0":
                continue
            # 一千万・一千億は「一」を残し、ほかの千・百・十の前では落とす
            one = c == "1" and unit and not (unit == "千" and g)
            four += ("" if one else _DIGITS[int(c)]) + unit
        out += four + ["", "万", "億", "兆"][g]
    return out


def _plain_counters(text: str) -> str:
    """漢数字にすると読み崩れる数え方を、かなにする。"""
    return re.sub(r"(?<![\d.,])1株", "ひとかぶ", text)


def kanji_numbers(text: str) -> str:
    """算用数字を漢数字に直す。算用数字のままだと、TTS が英語や中国語の読みに引きずられる。"""

    def conv(m: re.Match) -> str:
        whole, _, frac = m.group().replace(",", "").partition(".")
        return _kanji_int(whole) + ("点" + "".join(_DIGITS[int(c)] for c in frac) if frac else "")

    text = re.sub(r"[0-9.,]+", lambda m: unicodedata.normalize("NFKC", m.group()), text)
    text = _plain_counters(text)
    return re.sub(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?", conv, text)


_LETTERS = dict(
    zip(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "エー ビー シー ディー イー エフ ジー エイチ アイ ジェー ケー エル エム エヌ オー ピー キュー "
        "アール エス ティー ユー ブイ ダブリュー エックス ワイ ゼット".split(),
        strict=True,
    )
)


# 文頭の笑い声。「はは(母)」や「ふふ」で始まる普通の語と紛れないよう、区切りが続くものだけ
_LAUGH = re.compile(
    rf"(^|[{_END}「『])\s*(?:あは(?:は|っ)+|はは+っ?|[うえ]?[ふへ]{{2,}}っ?)(?:[、{_END}]+|$)"
)


def drop_laughter(text: str) -> str:
    """笑い声を落とす。読み上げると、わざとらしく聞こえるため。"""
    return _LAUGH.sub(r"\1", text)


def _rare(c: str) -> bool:
    """JIS 第2水準以降の漢字か。"""
    if not "\u4e00" <= c <= "\u9fff":
        return False
    b = c.encode("euc_jp", "replace")
    return len(b) < 2 or b[0] >= 0xD0


def rare_kanji_to_kana(text: str) -> str:
    """読み間違えやすい、珍しい漢字を含む語をひらがなにする(怪訝 → けげん)。pyopenjtalk が要る。"""
    if not any(map(_rare, text)):
        return text
    import pyopenjtalk

    for n in pyopenjtalk.run_frontend(text):
        word, kana = n["string"], n["read"]
        if any(map(_rare, word)) and re.fullmatch("[ァ-ヶー]+", kana):
            hira = "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in kana)
            text = text.replace(word, hira)
    return text


def spoken_form(text: str, terms: dict[str, str] | None = None) -> str:
    """翻訳専用モデルの訳を、読み上げ用の表記にする(英字・通貨・記号を読みに直す)。"""
    for k in sorted(terms or {}, key=len, reverse=True):
        # 前後が英数字のときは、別の語の一部なので触らない
        text = re.sub(rf"(?<![A-Za-z0-9]){re.escape(k)}(?![A-Za-z0-9])", terms[k], text)
    text = drop_laughter(text)
    num = r"(\d[\d,.]*\d|\d)((?:[万億兆]|\s?(?:million|billion))?)"
    for sign, unit in (("$", "ドル"), ("£", "ポンド"), ("€", "ユーロ")):
        text = re.sub(re.escape(sign) + num, rf"\1\2{unit}", text)
    text = re.sub(r"(?<=\d)\s?[%\uff05]", "パーセント", text)
    text = re.sub(r"[(\uff08][^()\uff08\uff09]*[)\uff09]", "", text)
    text = re.sub(r"[()\uff08\uff09]", "", text)  # 対になっていないかっこ
    # ダッシュ・コロン・斜線は、間を表す読点にする(時刻の 3:30 などは数字に挟まれるので残る)
    text = re.sub(r"\s*(?:[\u2014\u2015\u2500]+|(?<!\d)[:\uff1a/\uff0f](?!\d))\s*", "、", text)
    text = re.sub(r"\s*[&\uff06]\s*", "アンド", text)
    text = re.sub(r"、(?=[、。!?\uff01\uff1f」』])|(?<=[。!?\uff01\uff1f「『])、", "", text)
    # 大文字だけの略語は、1文字ずつ読む。複数形や所有格の s は落とす
    return re.sub(
        r"(?<![A-Za-z])([A-Z]{2,5})(?:'?s)?(?![A-Za-z])",
        lambda m: "".join(_LETTERS[c] for c in m.group(1)),
        text,
    )


_SCALE = r"(?:thousand|million|billion|trillion|[kKmMbB]\b)"


def lost_numbers(en: str, ja: str) -> list[str]:
    """原文に算用数字で書かれていて、訳に出てこない数。

    million などが付く数は、桁の区切りが変わる(300 million → 3億)ので見ない。
    """
    have = {n.lstrip("0") for n in re.findall(r"\d+(?:\.\d+)?", _plain_digits(ja))}
    out = []
    for m in re.finditer(r"(?<![\w.])(?<![A-Za-z]-)\d+(?:,\d{3})*(?:\.\d+)?", en):
        after = en[m.end() :]
        n = m.group().replace(",", "").lstrip("0")
        if not n or len(n.split(".")[0]) > 4 or re.match(rf"[\s-]*{_SCALE}", after):
            continue
        same = {n}
        if re.match(r"%| percent", after) and re.fullmatch(r"\d0", n):  # 70% → 7割
            same |= {n[0]} if f"{n[0]}割" in _plain_digits(ja) else set()
        if after.startswith("s") and len(n) == 4:  # 1960s → 60年代
            same.add(n[2:])
        if not same & have and not (n in _KATAKANA and _KATAKANA[n] in ja):
            out.append(m.group())
    return out


_KATAKANA = dict(
    zip(
        map(str, range(1, 11)),
        "ワン ツー スリー フォー ファイブ シックス セブン エイト ナイン テン".split(),
        strict=True,
    )
)


def _plain_digits(text: str) -> str:
    return re.sub(r"(?<=\d),(?=\d)", "", unicodedata.normalize("NFKC", text))


def finish(text: str) -> str:
    """文末に句点を補う。無いと TTS の文末の抑揚が不安定になる。"""
    return text if not text or text[-1] in _END + "」』" else text.rstrip("、,. ") + "。"


_SENT = re.compile(rf".+?(?:[{_END}]+[」』)\uff09]*|$)", re.DOTALL)


def _split_at(text: str, max_chars: int) -> list[str]:
    """長い文を読点の位置で、なるべく均等に分ける。読点が無ければ上限で切る。"""
    if len(text) <= max_chars:
        return [text]
    cuts = [m.end() for m in re.finditer(r"、", text) if 0 < m.end() < len(text)]
    if not cuts:
        cuts = [max_chars]
    # 上限に収まる切れ目のうち、中央に最も近いもの。無ければ中央に最も近い読点
    mid = len(text) / 2
    ok = [c for c in cuts if c <= max_chars and len(text) - c <= max_chars]
    c = min(ok or cuts, key=lambda c: abs(c - mid))
    return _split_at(text[:c], max_chars) + _split_at(text[c:], max_chars)


def split_sentences(text: str, max_chars: int = 80, min_chars: int = 12) -> list[str]:
    """訳文を文に分ける。

    `max_chars` を超える文は読点で分ける。`min_chars` 未満の短い文(「ええ。」など)は、
    単独で読ませると不安定になるので、隣の文とまとめて読ませる。
    """
    text = re.sub(r"\s*\n\s*", "", text).strip()
    parts: list[str] = []
    for m in _SENT.finditer(text):
        s = m.group().strip()
        if re.search(r"\w", s):
            parts += _split_at(s, max_chars)
        elif s and parts:
            parts[-1] += s
    out: list[str] = []
    for s in parts:
        if out and min(len(out[-1]), len(s)) < min_chars and len(out[-1]) + len(s) <= max_chars:
            out[-1] += s
        else:
            out.append(s)
    return out
