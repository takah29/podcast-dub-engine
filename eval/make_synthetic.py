"""動作確認用の、架空の英語対話を合成する(実在の人の声や発言を使わない)。

Qwen3-TTS の既製の声で台本を読み上げ、相づちは相手の発言に重ねる。正解の台本と話者が
分かっているので、ASR・話者分離・相づち処理の確認に使える。TTS ステージの環境で動かす:

    ~/.local/share/dub/envs/<版>/tts--qwen3_tts/bin/python eval/make_synthetic.py <出力先>
"""

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

VOICES = {"host": "Ryan", "guest": "Serena"}
# (話者, 台詞, 直前の発話に重ねるか)
SCRIPT = [
    (
        "host",
        "Welcome back to Small Numbers, the show where we take one tiny number and blow it way out of proportion. I'm Daniel Marsh.",
        False,
    ),
    (
        "guest",
        "And I'm Priya Nolan. Hi, everybody. So Daniel, today's number is fourteen. Fourteen percent.",
        False,
    ),
    ("host", "Fourteen percent of what?", False),
    (
        "guest",
        "Fourteen percent of all the coffee shops in this town closed last year. And, um, you know, at first I thought, okay, it's the rent, right? It's always the rent. But then I actually went and talked to the owners, and almost nobody mentioned the rent.",
        False,
    ),
    ("host", "Yeah.", True),
    ("host", "Wait, really? Nobody?", False),
    ("guest", "Nobody. What they kept talking about was milk.", False),
    ("host", "Milk. Like, the stuff you put in the coffee.", False),
    (
        "guest",
        "The very same. So here's the thing. The price of oat milk went up by about thirty cents a carton, which sounds like nothing. But a busy shop goes through two hundred cartons a week, and suddenly you're looking at three thousand dollars a year, just gone.",
        False,
    ),
    ("host", "Huh. So it's death by a thousand lattes.", False),
    ("guest", "Oh, that's terrible. I love it. Yes. Exactly that.", False),
    (
        "host",
        "This episode is brought to you by Maple Ledger, the accounting app for people who hate accounting. Try it free for thirty days at maple ledger dot com slash numbers.",
        False,
    ),
    (
        "host",
        "Okay, so did anybody find a way around it? Or is everyone just, I don't know, raising prices and hoping for the best?",
        False,
    ),
    (
        "guest",
        "Did anybody find a way around it? Well, one owner did. She started charging for the cup instead of the coffee. Bring your own mug, and it's a dollar cheaper. She told me, honestly, I wish I'd done it five years ago.",
        False,
    ),
    ("host", "Did it work?", False),
    ("guest", "Yeah.", False),
    (
        "host",
        "Well, there you go. Fourteen percent closed, and one of them started selling cups. That's our show. Thanks, Nora.",
        False,
    ),
    ("guest", "Thanks, Daniel. See you next week.", False),
]


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", device_map="cuda:0", dtype=torch.bfloat16
    )
    sr, end, parts, truth = 24000, 0.4, [], []
    for i, (who, text, overlap) in enumerate(SCRIPT):
        torch.manual_seed(i)
        wavs, sr = model.generate_custom_voice(text=text, language="English", speaker=VOICES[who])
        x = np.asarray(wavs[0], dtype=np.float32)
        on = np.flatnonzero(np.abs(x) > 0.01)
        x = x[on[0] : on[-1]] if len(on) else x
        x *= (0.35 if overlap else 0.7) / np.abs(x).max()
        # 重ねる相づちは、直前の発話の途中に置く
        start = (
            truth[-1]["start"] + (truth[-1]["end"] - truth[-1]["start"]) * 0.62
            if overlap
            else end + 0.25
        )
        parts.append((start, x))
        truth.append(
            {
                "speaker": who,
                "text": text,
                "start": start,
                "end": start + len(x) / sr,
                "overlap": overlap,
            }
        )
        if not overlap:
            end = start + len(x) / sr
    mix = np.zeros(int((end + 1) * sr), dtype=np.float32)
    for start, x in parts:
        a = int(start * sr)
        mix[a : a + len(x)] += x
    sf.write(out / "audio.flac", mix, sr)
    (out / "truth.json").write_text(json.dumps(truth, ensure_ascii=False, indent=2), "utf-8")
    meta = {
        "show": "Small Numbers",
        "title": "Fourteen percent",
        "show_notes": "Daniel Marsh and Priya Nolan look at why coffee shops are closing.",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), "utf-8")
    print(f"{end:.0f} 秒 → {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
