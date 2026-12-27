from __future__ import annotations

from dataclasses import dataclass

from ..schemas import Transcript


@dataclass(frozen=True)
class Cue:
    """字幕の1枚"""

    start: float
    end: float
    text: str


def srt_time(t: float) -> str:
    ms = round(max(t, 0.0) * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def to_srt(cues: list[Cue]) -> str:
    """SRT の形にする"""
    blocks = [
        f"{n}\n{srt_time(c.start)} --> {srt_time(c.end)}\n{c.text}\n" for n, c in enumerate(cues, 1)
    ]
    return "\n".join(blocks)


def sentence_cues(sentences: list[tuple[str, str, float, float, str]]) -> list[Cue]:
    """(発話 ID, 話者の名前, 開始, 終了, 文) を字幕にする。名前は、話し手が変わった最初の文に付ける"""
    out: list[Cue] = []
    prev_utt, prev_name = None, None
    for utt, name, start, end, text in sentences:
        if utt != prev_utt and name != prev_name and name:
            text = f"({name}){text}"
        out.append(Cue(start, end, text))
        prev_utt, prev_name = utt, name
    return out


def clock(t: float) -> str:
    m, s = divmod(int(t), 60)
    return f"{m:02d}:{s:02d}"


SKIP_LABEL = {"ad": "広告のため読み上げていません"}


def bilingual_text(tr: Transcript) -> str:
    """発話ごとに、日本語音声での時刻・話者・訳・原文を並べる。広告は原文だけ載せる"""
    lines = [tr.title, ""] if tr.title else []
    for it in tr.items:
        label = SKIP_LABEL.get(it.reason or "")
        if it.skip and not label:
            continue
        who = it.speaker_name or it.speaker
        if it.skip:
            lines += [f"[--:--] {who}({label})", it.en, ""]
            continue
        at = clock(it.ja_start) if it.ja_start is not None else "--:--"
        cut = [f"(省略した広告: {x})" for x in it.cut]
        lines += [f"[{at}] {who}", it.ja, it.en, *cut, ""]
    return "\n".join(lines)
