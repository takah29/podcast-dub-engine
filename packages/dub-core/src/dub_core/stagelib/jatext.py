"""日本語の訳文を、読み上げ用の表記に直し、読み上げ単位に分ける。"""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

from .cer import edit_distance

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


# VoxCPM2 が決まって読み間違え、かなにすると直った語(または減った語)。1語だけの間違いなので、検査は通ってしまう
_MISREAD = {
    # かる、かんて。価値観まで、楽観など、熟語の「観」は変えない
    r"(?:(?<![一-龥])|(?<=映画))観(?=[るてたまなれよろせ]|に[行来い]|られ)": "見",
    "言語道断": "ごんごどうだん",
    "下院": "カイン",  # ひらがなだと「かいいん」になる
    "左派": "サハ",
    "年次報告": "ねんじ報告",
    "一堂に会": "一堂にかい",
    "批評家": "ひひょうか",
    "並外れ": "なみはずれ",
    "捨て去": "すてさ",
    "米ドル": "べいドル",
    "興行": "こうぎょう",
    "伏線": "ふくせん",
    "欠陥": "けっかん",
    "借入": "かりいれ",
    "隔週": "かくしゅう",
    "隔た": "へだた",
    "省察": "せいさつ",
    "苦味": "にがみ",
    "痛手": "いたで",
    "止ん(?=だり)": "やん",
}


def fix_misread(text: str) -> str:
    """読み上げモデルが読み間違える語を、かなにする。"""
    for was, now in _MISREAD.items():
        text = re.sub(was, now, text)
    return text


def rare_kanji_to_kana(text: str) -> str:
    """読み間違えやすい、珍しい漢字を含む語をひらがなにする(怪訝 → けげん)。pyopenjtalk が要る。"""
    if not any(map(_rare, text)):
        return text
    import pyopenjtalk

    for n in pyopenjtalk.run_frontend(text):
        word, kana = n["string"], n["read"]
        if any(map(_rare, word)) and re.fullmatch("[ァ-ヶー]+", kana):
            text = text.replace(word, _hiragana(kana))
    return text


def kanji_words(text: str) -> list[tuple[str, str]]:
    """漢字を含む名詞のまとまり(続く名詞・接頭詞・接尾をつなげる)と、pyopenjtalk の読み(カタカナ)。

    辞書に無い語(人新世)は1字ずつに分かれ、字面から読みを推量される。つなげて1語として確かめる。
    pyopenjtalk が要る。
    """
    import pyopenjtalk

    out, word, read = [], "", ""

    def flush() -> None:
        if re.search("[\u4e00-\u9fff]", word) and re.fullmatch("[ァ-ヶー]+", read):
            out.append((word, read))

    for n in pyopenjtalk.run_frontend(text):
        noun = n["pos"] == "名詞" and n["pos_group1"] != "数" and n["pos_group2"] != "助数詞"
        part = noun or (n["pos"] == "接頭詞" and n["pos_group1"] == "名詞接続")
        if part:
            word, read = word + n["string"], read + n["read"]
            continue
        flush()
        word, read = "", ""
    flush()
    return out


def apply_readings(text: str, readings: dict[str, str]) -> str:
    """読みを確かめて直した語を、かなで書く(長い語から)。"""
    for word in sorted(readings, key=len, reverse=True):
        text = text.replace(word, _hiragana(readings[word]))
    return text


def _was_heard(read: str, got: str) -> bool:
    """語の読みが、聞き取り結果の読みにあるか。

    前の語の終わりと同じ母音で始まる語は、文の読みでは頭が長音になる(これはあり方 → コレワーリカタ)。
    """
    return read in got or (read[:1] in tuple("アイウエオ") and "ー" + read[1:] in got)


def missed_nouns(text: str, heard: str) -> list[str]:
    """聞き取り結果に読みが出てこない漢字の名詞(3拍以上)。pyopenjtalk が要る。

    長い文では、1語を読み違えても(不公平 → 公平)全体の一致率はほとんど下がらない。
    """
    import pyopenjtalk

    from .cer import normalize_reading, reading

    got = reading(heard.replace("&", "アンド"))
    out = []
    for n in pyopenjtalk.run_frontend(text):
        read = normalize_reading(n["pron"].replace("’", ""))
        noun = n["pos"] == "名詞" and n["pos_group1"] not in ("数", "接尾")
        kanji = re.search("[\u4e00-\u9fff]", n["string"])
        if noun and kanji and len(read) >= 3 and not _was_heard(read, got):
            out.append(n["string"])
    return out


def kana_for_missed(text: str, heard: str) -> str:
    """聞き取り結果に読みが出てこない漢字の語を、ひらがなにする。pyopenjtalk が要る。

    漢字の読み損ない(核融合 → かくよう)は、かなで渡すと直ることが多い。
    """
    import pyopenjtalk

    from .cer import normalize_reading, reading

    got = reading(heard)
    words = pyopenjtalk.run_frontend(text)
    kanji = [bool(re.search("[\u4e00-\u9fff]", n["string"])) for n in words]
    missed = [
        k
        and n["pos"] in ("名詞", "動詞", "形容詞")
        and n["pos_group1"] != "数"
        and (n["pos"] == "名詞" or len(n["read"]) > 2)  # 「言い」などは長音の扱いで食い違う
        and not _was_heard(normalize_reading(n["pron"].replace("’", "")), got)
        for n, k in zip(words, kanji, strict=True)
    ]
    out = []
    for i, n in enumerate(words):
        # 「核」+「融合」のように1字の語が隣にあれば、合わせて直す(核ゆうごう では読みにくい)
        near = any(missed[k] for k in (i - 1, i + 1) if 0 <= k < len(words))
        one = len(n["string"]) == 1 and n["pos"] == "名詞" and n["pos_group1"] != "数"
        if (missed[i] or (kanji[i] and one and near)) and re.fullmatch("[ァ-ヶー]+", n["read"]):
            out.append((n["string"], _hiragana(n["read"])))
    at = 0
    for word, kana in out:
        k = text.find(word, at)
        if k >= 0:
            text, at = text[:k] + kana + text[k + len(word) :], k + len(kana)
    return text


def _hiragana(kana: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in kana)


def new_doubling(old: str, new: str) -> str:
    """直した訳にだけある、かなの重なり(うまくくいった)。書き損じの疑いがある。"""
    # ええ・まま・おお・いい・ここ・とと(〜することと、)は普通に出てくる
    found = re.findall(r"([ぁ-ん])\1", new)
    return next((c * 2 for c in found if c not in "えまおいこと" and c * 2 not in old), "")


def small_fixes(old: str, new: str) -> str:
    """校正した文から、助詞や活用の小さな直しだけを元の文に反映する。言い換えや表記の変更は捨てる。"""
    out, last = [], 0
    for op, i, j, k, m in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        a, b = old[i:j], new[k:m]
        kana = re.fullmatch(r"[ぁ-ん]*", a + b) and len(a) <= (1 if b else 2) and len(b) <= 2
        # 文末を変えると、時制や、問いかけかどうかが変わる
        ends = old[j : j + 1] in ("", *_END)
        # 個人の個人的な。「本当に、本当に」のような強調は残す
        twice = not b and len(a) >= 2 and "、" not in a and a[:2] in old[max(0, i - 4) : i]
        if (kana and not ends) or twice:
            out += [old[last:i], b]
            last = j
    return "".join(out) + old[last:]


def changes(old: str, new: str) -> str:
    """どこを変えたかを、前後の字を付けて短く書く。"""
    return " ".join(
        f"{old[max(0, i - 6) : i]}[{old[i:j]}→{new[k:m]}]{old[j : j + 6]}"
        for op, i, j, k, m in SequenceMatcher(None, old, new, autojunk=False).get_opcodes()
        if op != "equal"
    )


def lost_names(old: str, new: str) -> set[str]:
    """直した訳から消えた人名(カタカナの・つなぎ)。認識の誤りに合わせて、正しい名前を壊すことがある。"""
    return set(re.findall(_NAME, old)) - set(re.findall(_NAME, new))


_NAME = r"[ァ-ヶー]+(?:・[ァ-ヶー]+)+"


def _sound(name: str) -> str:
    """表記の揺れ(長音、促音、ヴとブ)を除いた、名前の音。"""
    for a, b in (("ヴァ", "バ"), ("ヴィ", "ビ"), ("ヴェ", "ベ"), ("ヴォ", "ボ"), ("ヴ", "ブ")):
        name = name.replace(a, b)
    return re.sub("[ーッ]", "", name)


def unify_names(text: str, names: list[str], people: list[str] | None = None) -> str:
    """「メーガン・ハッカーティ」のような表記の揺れを、決めた名前(メガン・ハッカーティ)にそろえる。

    似ているだけでは変えない。「シー・シェイプト」と「ケー・シェイプト」は、別の語である。
    ただし people(話者の名前)は、姓が同じで名が少しだけ違えば、同じ人の揺れとみなす
    (ダレリン・ヴァスク → ドゥレリン・ヴァスク)。
    """
    firsts = {n.partition("・")[0] for n in people or []}
    for who in filter(lambda n: re.fullmatch(_NAME, n), people or []):
        first, _, last = who.partition("・")

        def same(m: re.Match, who: str = who, first: str = first) -> str:
            near = len(first) >= 4 and edit_distance(m.group(1), first) <= 2
            return who if near and m.group(1)[-1] == first[-1] else m.group()

        text = re.sub(rf"(?<![ァ-ヶー・])([ァ-ヶー]+)・{last}(?![ァ-ヶー・])", same, text)

        def given(m: re.Match, first: str = first) -> str:
            x = m.group()
            return first if x not in firsts and edit_distance(x, first) == 1 else x

        if (
            len(first) >= 5
        ):  # 名だけで呼ぶとき。頭の2字と最後の字が同じで、1字だけ違う(ドゥレロンさん)
            text = re.sub(
                rf"(?<![ァ-ヶー・]){first[:2]}[ァ-ヶー]+{first[-1]}(?![ァ-ヶー・])", given, text
            )
    known = {_sound(n): n for n in reversed(names) if re.fullmatch(_NAME, n)}
    return re.sub(_NAME, lambda m: known.get(_sound(m.group()), m.group()), text)


def long_kana_title(text: str) -> bool:
    """『』の中に、意味の取れない長いカタカナ(題名の副題まで音で写したもの)があるか。"""
    return bool(re.search(r"『[^』]*[ァ-ヶー・、]{36,}", text))


# LLM が英字のまま残しやすい語。聞き直すと時間がかかるので、ここで読みにする
_WORDS = {
    "youtube": "ユーチューブ",
    "tiktok": "ティックトック",
    "chatgpt": "チャットジーピーティー",
    "openai": "オープンエーアイ",
    "google": "グーグル",
    "apple": "アップル",
    "amazon": "アマゾン",
    "microsoft": "マイクロソフト",
    "netflix": "ネットフリックス",
    "facebook": "フェイスブック",
    "instagram": "インスタグラム",
    "linkedin": "リンクトイン",
    "paypal": "ペイパル",
    "iphone": "アイフォーン",
    "ipad": "アイパッド",
    "wi-fi": "ワイファイ",
    "wifi": "ワイファイ",
    "todo": "トゥードゥー",
    "jr.": "ジュニア",
    "jr": "ジュニア",
}
_WORD = re.compile(
    rf"(?<![A-Za-z])(?:{'|'.join(map(re.escape, _WORDS))})(?![A-Za-z])", re.IGNORECASE
)


# 全角の英数字 → 半角
_HALF = {c + 0xFEE0: c for c in range(0x30, 0x7B) if chr(c).isalnum()}


def spoken_form(text: str, terms: dict[str, str] | None = None) -> str:
    """翻訳専用モデルの訳を、読み上げ用の表記にする(英字・通貨・記号を読みに直す)。"""
    text = text.translate(_HALF)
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
    # 「行って」は、いって とも読める。おこなって と読むのが明らかなものは、かなにする
    text = re.sub(r"(?<=を)行(?=っ[てた])|(?<=[がも])行(?=って[いお])", "おこな", text)
    text = text.replace("ックスィ", "クシ")  # インデックスィング → インデクシング
    # 一人称は「私」にそろえる。話者の性別や人柄を、名前や話題から決めつけない
    text = re.sub(
        r"(?:俺|(?<![下公家従忠])僕)(たち|ら)?", lambda m: "私" + "たち" * bool(m[1]), text
    )
    # 話し手の性別を感じさせる語尾(嬉しいことはないわ!)
    text = re.sub(r"(?<=[いたるだうくすむぶつ])わ(?=[よね]?[。!?\uff01\uff1f」])", "", text)
    # .org の読み。「オー・ジー」「オー・アール」と、字が抜けやすい
    text = re.sub(
        r"ドット・?オー(?:・?アール)?(?:・?ジー)?(?![ァ-ヶー])", "ドット・オーアールジー", text
    )
    text = _WORD.sub(lambda m: _WORDS[m.group().lower()], text)
    # 大文字だけの略語は、1文字ずつ読む。複数形や所有格の s は落とす
    text = spell_letters(text)
    # 名前の直後の肩書は、つなげて読まない(ブアンシーイーオー)
    return re.sub(
        r"(?<=・)([ァ-ヶー]{2,}?)(シー(?:イー|エフ|オー|ティー)オー)(?![ァ-ヶー])", r"\1・\2", text
    )


def spell_letters(text: str) -> str:
    """大文字の略語を、1文字ずつの読みにする(NPR → エヌピーアール)。"""
    return re.sub(
        r"(?<![A-Za-z])([A-Z]{2,5})(?:'?s)?(?![A-Za-z])",
        lambda m: "".join(_LETTERS[c] for c in m.group(1)),
        text,
    )


_SCALE = r"(?:thousand|grand\b|million|billion|trillion|[kKmMbB]\b)"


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
        if n == "30" and en[: m.start()].endswith(":") and "半" in ja:  # 11:30 → 11時半
            continue
        if not same & have and not (n in _KATAKANA and _KATAKANA[n] in ja):
            out.append(m.group())
    return out


# 題名などで、数を音で書いたもの(30 Rock → サーティー・ロック)
_KATAKANA = dict(
    zip(
        map(str, [*range(1, 11), *range(20, 100, 10)]),
        (
            "ワン ツー スリー フォー ファイブ シックス セブン エイト ナイン テン "
            "トゥエンティ サーティ フォーティ フィフティ シックスティ セブンティ エイティ ナインティ"
        ).split(),
        strict=True,
    )
)

DIGIT_NAMES = {k: v for k, v in _KATAKANA.items() if len(k) == 1}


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
