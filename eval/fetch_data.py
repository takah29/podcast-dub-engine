"""評価用の回の音声と show notes を、各番組の RSS から eval/data/<show>/<episode>/ に取得する。

公式文字起こしは、BBC はページから取得する。NPR は自動取得を拒否するので、ブラウザで開いて
本文を `transcript_raw.txt` に保存しておく。Marketplace Tech には公式の文字起こしが無い。
"""

from __future__ import annotations

import html
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
UA = {"User-Agent": "podcast-client/1.0"}
FEEDS = {
    "indicator": "https://feeds.npr.org/510325/podcast.xml",
    "marketplace-tech": "https://feeds.publicradio.org/public_feeds/marketplace-tech",
    "6min-english": "https://podcasts.files.bbci.co.uk/p02pc9tn.rss",
}
NAMES = {
    "indicator": "The Indicator from Planet Money (NPR)",
    "marketplace-tech": "Marketplace Tech",
    "6min-english": "6 Minute English (BBC Learning English)",
}
# (番組, 配信日, 文字起こしページ)
EPISODES = [
    ("indicator", "2026-12-18", "https://www.npr.org/transcripts/nx-s1-6083959"),
    ("indicator", "2026-12-02", "https://www.npr.org/transcripts/nx-s1-6060852"),
    ("indicator", "2026-12-01", "https://www.npr.org/transcripts/nx-s1-6059392"),
    ("marketplace-tech", "2026-12-16", None),
    ("marketplace-tech", "2026-12-07", None),
    ("marketplace-tech", "2026-12-04", None),
    (
        "6min-english",
        "2026-12-10",
        "https://www.bbc.co.uk/learningenglish/english/features/6-minute-english_2026/ep-261210",
    ),
    (
        "6min-english",
        "2026-10-29",
        "https://www.bbc.co.uk/learningenglish/english/features/6-minute-english_2026/ep-261029",
    ),
]


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return r.read()


def to_text(page: str) -> str:
    page = re.sub(r"(?is)<(script|style|nav|footer|header)[^>]*>.*?</\1>", " ", page)
    page = re.sub(r"(?i)</(p|div|li|h\d)>|<br[^>]*>", "\n", page)
    lines = html.unescape(re.sub(r"<[^>]+>", " ", page)).split("\n")
    return "\n".join(s for s in (" ".join(x.split()) for x in lines) if s)


def main() -> None:
    feeds = {}
    for show, date, page in EPISODES:
        if show not in feeds:
            feeds[show] = ET.fromstring(get(FEEDS[show])).findall(".//item")
        item = next(
            i
            for i in feeds[show]
            if parsedate_to_datetime(i.findtext("pubDate")).date().isoformat() == date
            and "thank you" not in (i.findtext("title") or "").lower()
        )
        d = DATA / show / date
        d.mkdir(parents=True, exist_ok=True)
        audio = d / "audio.mp3"
        if not audio.exists():
            audio.write_bytes(get(item.find("enclosure").attrib["url"]))
        meta = {
            "show": NAMES[show],
            "title": item.findtext("title").strip(),
            "show_notes": to_text(item.findtext("description") or ""),
        }
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), "utf-8")
        raw = d / "transcript_raw.txt"
        if not raw.exists() and page and "bbc.co.uk" in page:
            raw.write_text(to_text(get(page).decode("utf-8", "replace")), "utf-8")
        state = "あり" if raw.exists() else f"なし → {page or item.findtext('link')}"
        print(f"{show}/{date} {meta['title']} | 文字起こし: {state}")


if __name__ == "__main__":
    main()
