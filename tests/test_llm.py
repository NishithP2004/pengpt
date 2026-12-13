import json
import os
import sys
import types

import pytest
from PIL import Image

from inference import hand
from inference.tracing import MODEL, OPENAI_MODEL, Transcriber, llm_provider


class Usage:
    def __init__(self, inn=100, out=20, openai=False):
        if openai:
            self.prompt_tokens, self.completion_tokens = inn, out
        else:
            self.input_tokens, self.output_tokens = inn, out


def cells(n=1, text="Hello", legibility=9):
    return json.dumps({"cells": [{"n": k + 1, "text": text, "legibility": legibility} for k in range(n)]})


class FakeAnthropic:
    def __init__(self, body=None, stop="end_turn"):
        self.calls, self.body, self.stop = [], body or cells(), stop
        self.beta = types.SimpleNamespace(messages=types.SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        block = types.SimpleNamespace(type="text", text=self.body)
        return types.SimpleNamespace(usage=Usage(), stop_reason=self.stop, content=[block])


class FakeOpenAI:
    def __init__(self, body=None, finish="stop", refusal=None):
        self.calls, self.body, self.finish, self.refusal = [], body or cells(), finish, refusal
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        msg = types.SimpleNamespace(content=self.body, refusal=self.refusal)
        choice = types.SimpleNamespace(finish_reason=self.finish, message=msg)
        return types.SimpleNamespace(choices=[choice], usage=Usage(openai=True))


def test_llm_provider_prefers_anthropic_then_openai(monkeypatch):
    monkeypatch.delenv("PENGPT_LLM_PROVIDER", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a")
    monkeypatch.setenv("OPENAI_API_KEY", "o")
    assert llm_provider() == "anthropic"
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert llm_provider() == "openai"
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY or OPENAI_API_KEY"):
        llm_provider()


def test_llm_provider_flag_and_env_force_openai(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a")
    monkeypatch.setenv("OPENAI_API_KEY", "o")
    monkeypatch.setenv("PENGPT_LLM_PROVIDER", "openai")
    assert llm_provider() == "openai"
    monkeypatch.delenv("PENGPT_LLM_PROVIDER")
    assert llm_provider("openai") == "openai"
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        llm_provider("openai")
    with pytest.raises(SystemExit, match="anthropic or openai"):
        llm_provider("gemini")


def test_transcriber_anthropic_path_unchanged():
    fake = FakeAnthropic()
    t = Transcriber(client=fake, provider="anthropic")
    assert t.model == MODEL
    assert t.read([Image.new("RGB", (20, 20), "white")]) == [("Hello", 9)]
    assert fake.calls[0]["model"] == MODEL and "output_config" in fake.calls[0]
    fake.stop = "refusal"
    assert t.read([Image.new("RGB", (20, 20), "white")]) == [("", 0)]


def test_transcriber_openai_reads_cells_and_skips_anthropic(monkeypatch):
    sys.modules.pop("anthropic", None)
    fake = FakeOpenAI()
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")
    t = Transcriber(client=fake, provider="openai")
    assert t.model == "gpt-4o-mini"
    assert t.read([Image.new("RGB", (20, 20), "white")]) == [("Hello", 9)]
    call = fake.calls[0]
    assert call["model"] == "gpt-4o-mini" and call["response_format"]["type"] == "json_schema"
    assert call["max_completion_tokens"] == 16000 and "max_tokens" not in call and "temperature" not in call
    assert call["messages"][0]["content"][0]["type"] == "image_url"
    assert "anthropic" not in sys.modules
    fake.finish, fake.body = "content_filter", None
    assert t.read([Image.new("RGB", (20, 20), "white")]) == [("", 0)]


def test_transcriber_default_openai_model(monkeypatch):
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    t = Transcriber(client=FakeOpenAI(), provider="openai")
    assert t.model == OPENAI_MODEL


def test_hand_cli_mentions_both_keys_when_none_are_set(tmp_path, monkeypatch):
    photo = tmp_path / "sample.png"
    Image.new("RGB", (8, 8), "white").save(photo)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("PENGPT_LLM_PROVIDER", raising=False)
    monkeypatch.setattr(sys, "argv", ["hand.py", str(photo), "--out", "me"])
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY or OPENAI_API_KEY"):
        hand.main()


def test_hand_cli_openai_key_is_enough(tmp_path, monkeypatch):
    photo = tmp_path / "sample.png"
    Image.new("RGB", (8, 8), "white").save(photo)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(sys, "argv", ["hand.py", str(photo), "--out", "me"])
    monkeypatch.setattr(hand.mini, "fetch", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("fetch")))
    with pytest.raises(RuntimeError, match="fetch"):
        hand.main()


def test_hand_cli_provider_flag_sets_model(tmp_path, monkeypatch):
    photo = tmp_path / "sample.png"
    Image.new("RGB", (8, 8), "white").save(photo)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(sys, "argv", ["hand.py", str(photo), "--out", "me", "--provider", "openai", "--llm-model", "gpt-4o-mini"])
    monkeypatch.setattr(hand.mini, "fetch", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("fetch")))
    with pytest.raises(RuntimeError, match="fetch"):
        hand.main()
    assert os.environ["OPENAI_MODEL"] == "gpt-4o-mini"


def test_hand_cli_reports_boxing_stats_when_no_words(tmp_path, monkeypatch):
    photo = tmp_path / "blank.png"
    Image.new("RGB", (200, 100), "white").save(photo)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(sys, "argv", ["hand.py", str(photo), "--out", "me", "--debug"])
    monkeypatch.setattr(hand.mini, "fetch", lambda *a, **k: None)
    with pytest.raises(SystemExit, match=r"found 0 words.*boxing:.*components") as err:
        hand.main()
    assert "ruled_px" in str(err.value)
