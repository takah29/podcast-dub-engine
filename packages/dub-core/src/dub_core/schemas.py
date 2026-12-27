# ステージ間とサービスとの受け渡しに使う JSON の形。時刻はすべて秒。
# transcript.json と manifest.json の形を変えるときは、SCHEMA_VERSION を上げる

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field

from .fsutil import write_atomic

SCHEMA_VERSION = 1


class Doc(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @classmethod
    def load(cls, path: str | Path) -> Self:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))

    def save(self, path: str | Path) -> None:
        write_atomic(path, self.model_dump_json(indent=2) + "\n")


class Part(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---- 入力 ----------------------------------------------------------------


# `--meta` で渡す番組・回の情報
class Meta(Doc):
    show: str | None = None
    title: str | None = None
    show_notes: str | None = None
    transcript_path: str | None = Field(None, description="公式文字起こし(VTT/SRT/JSON/TXT)")
    glossary: dict[str, str] = Field(default_factory=dict, description="英語 → 日本語の指定訳")


# ---- 1 prepare -------------------------------------------------------------


class Span(Part):
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


class Vad(Doc):
    duration: float
    segments: list[Span]


# ---- 2 asr -----------------------------------------------------------------


class Word(Part):
    text: str
    start: float
    end: float
    speaker: str | None = None


class AsrSegment(Span):
    text: str
    words: list[Word]


class Asr(Doc):
    source: Literal["asr", "official"] = "asr"
    model: str
    segments: list[AsrSegment]


# ---- 3 diarize ---------------------------------------------------------------


class DiarSegment(Span):
    speaker: str


class Diar(Doc):
    model: str
    segments: list[DiarSegment] = Field(description="話者どうしの重なりを含みうる")


class Turn(Span):
    id: str
    speaker: str
    text: str
    words: list[Word]
    kind: Literal["speech", "backchannel"] = "speech"


class Turns(Doc):
    turns: list[Turn]


# ---- 4 refs --------------------------------------------------------------------


class Ref(Part):
    speaker: str
    path: str | None = Field(None, description="作業ディレクトリからの相対パス。None なら標準音声")
    text: str = Field("", description="手本音声の英語の書き起こし")
    duration: float = 0.0
    origin: Literal["episode", "show_cache", "none"] = "episode"
    note: str = ""


class Refs(Doc):
    refs: list[Ref]


# ---- 5 translate -----------------------------------------------------------------


# 話者ごとの口調
class SpeakerStyle(Part):
    speaker: str
    name: str = ""
    role: str = ""
    first_person: str = "私"
    tone: str = ""


SkipReason = Literal["backchannel", "filler", "ad"]


class TranslationItem(Part):
    id: str
    ja: str = ""
    skip: bool = False
    reason: SkipReason | None = None
    cut: list[str] = Field(
        default_factory=list, description="発話の一部だけを広告として省いたときの、省いた原文"
    )


class Point(Part):
    text: str
    ids: list[str] = Field(description="根拠の発話の ID。1つ以上")


class Chapter(Part):
    id: str = Field(description="話題が始まる発話の ID")
    title: str


class Translation(Doc):
    model: str
    speakers: list[SpeakerStyle] = Field(default_factory=list)
    items: list[TranslationItem]
    points: list[Point] = Field(default_factory=list)
    chapters: list[Chapter] = Field(default_factory=list)


# ---- 6 tts ---------------------------------------------------------------------------


class TtsTry(Part):
    duration: float
    heard: str | None = Field(None, description="書き取り。検査がまだなら null")
    cer: float | None = Field(None, description="読みの違い。長すぎるなどの減点を含む")
    why: str = ""
    cuts: int = Field(0, description="文末の途切れで捨てた回数")


# 読み上げの単位(文)。音声は `tts/<utt_id>_<index>.wav`
class TtsSegment(Part):
    utt_id: str
    index: int
    text: str
    path: str
    duration: float
    cer: float | None = None
    heard: str = ""
    attempts: int = 1
    status: Literal["ok", "failed", "fallback"] = "ok"
    tries: list[TtsTry] = Field(default_factory=list, description="読んだ順")


class Qc(Doc):
    model: str
    judge: str
    threshold: float
    segments: list[TtsSegment]


# ---- 7 assemble --------------------------------------------------------------------------


class TranscriptItem(Part):
    id: str
    speaker: str
    speaker_name: str = ""
    start: float = Field(description="元音声での開始時刻")
    end: float
    ja_start: float | None = Field(None, description="日本語音声での開始時刻(skip なら null)")
    ja_end: float | None = None
    en: str
    ja: str
    skip: bool = False
    reason: SkipReason | None = None
    cut: list[str] = Field(
        default_factory=list,
        description="発話の一部だけを広告として省いたときの、省いた原文。en の中の、続いた部分ごと",
    )


class Transcript(Doc):
    schema_version: int = SCHEMA_VERSION
    engine_version: str
    title: str | None = None
    duration: float
    items: list[TranscriptItem]
    points: list[Point] = Field(default_factory=list, description="要点。作れなければ空")
    chapters: list[Chapter] = Field(default_factory=list, description="目次。作れなければ空")


# ---- manifest ---------------------------------------------------------------------------------


class StageRecord(Part):
    status: Literal["running", "done", "failed"]
    adapter: str
    models: list[str] = Field(default_factory=list)
    config_hash: str
    input_hash: str
    started_at: str
    seconds: float | None = None
    peak_vram_mb: int | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class Manifest(Doc):
    schema_version: int = SCHEMA_VERSION
    engine_version: str
    config_hash: str
    source: str
    source_sha256: str
    status: Literal["running", "done", "done_with_fallback", "failed"] = "running"
    stages: dict[str, StageRecord] = Field(default_factory=dict)


# ---- 番組名や紹介文の翻訳(`dub translate-text`) ----------------------------------------------


# 1つの話題の文章。前の訳を、後の訳の文脈に使う
class TextItem(Doc):
    id: str
    context: str = ""  # 訳の手がかり(番組名など)。訳文には出ない
    texts: list[str]


class Texts(Doc):
    items: list[TextItem]


# ---- core とステージのプロセス間 --------------------------------------------------------------


# コアがステージのプロセスに渡す依頼
class StageRequest(Doc):
    stage: str
    adapter: str
    params: dict[str, Any]
    workdir: str
    show_dir: str
    source: str | None
    meta: Meta
    engine_version: str


# ステージがコアに返す記録
class StageResult(Doc):
    models: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    fallbacks: int = 0
