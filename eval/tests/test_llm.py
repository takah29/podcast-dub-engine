import json

from dub_eval.llm import JudgeLLM


def test_retry_raises_temperature_and_resumes(tmp_path, monkeypatch):
    seen = []

    def fake(self, prompt, temperature):
        seen.append(temperature)
        return f"{prompt}{len(seen)}"

    monkeypatch.setattr(JudgeLLM, "_ask", fake)
    cache = tmp_path / "c.jsonl"
    llm = JudgeLLM(cache=cache)
    assert [llm.ask("a"), llm.ask("a"), llm.ask("b")] == ["a1", "a2", "b3"]
    assert seen == [0, 0.7, 0]
    assert len([json.loads(x) for x in cache.read_text("utf-8").splitlines()]) == 3
    # 再開すると最後の応答を使い、それも読めなければ温度を上げて聞く
    again = JudgeLLM(cache=cache)
    assert [again.ask("a"), again.ask("a")] == ["a2", "a4"]
    assert seen[-1] == 0.7
