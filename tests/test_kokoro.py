"""Kokoro provider: voice resolution, CLI wiring and (when installed) real
synthesis."""

import importlib.util
import io
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from pydub import AudioSegment

from tts import kokoro
from tts import tts as tts_mod


@pytest.mark.parametrize("voice,language,expected", [
    ("ef_dora", "en", ("ef_dora", "e")),     # the voice prefix wins over -l
    ("bf_emma", "es", ("bf_emma", "b")),
    ("nova", "es", ("ef_dora", "e")),        # the CLI's OpenAI default
    ("nova", "en", ("af_heart", "a")),
    (None, "en", ("af_heart", "a")),
    ("nova", "ES", ("ef_dora", "e")),
    ("nova", "xx", ("af_heart", "a")),       # unknown language
    ("af_", "en", ("af_heart", "a")),        # malformed voice
])
def test_resolve_voice(voice, language, expected):
    assert kokoro.resolve_voice(voice, language) == expected


def test_default_voices_match_their_language_code():
    assert all(v[0] == code for code, v in kokoro.DEFAULT_VOICES.items())
    assert set(kokoro.LANG_CODES.values()) <= set(kokoro.DEFAULT_VOICES)


def _run(tmp_path, argv, text="Hello there."):
    input_file = tmp_path / "input.md"
    input_file.write_text(text)
    with patch.object(sys, "argv", ["tts"] + argv + [str(input_file)]), \
            patch("tts.tts.combine_chunks") as combine, \
            patch("tts.tts.kokoro.kokoro_tts", return_value="c.mp3") as provider:
        tts_mod.main()
    return provider, combine


def test_cli_passes_voice_and_language(tmp_path):
    provider, combine = _run(tmp_path, ["--kokoro", "-v", "em_alex", "-l", "es",
                                        "-o", "out.mp3"])
    kwargs = provider.call_args.kwargs
    assert kwargs["voice"] == "em_alex"
    assert kwargs["language"] == "es"
    assert combine.call_args.args[1] == "out_em_alex.mp3"


def test_cli_defaults_to_af_heart(tmp_path):
    provider, _ = _run(tmp_path, ["--kokoro"])
    assert provider.call_args.kwargs["voice"] == "af_heart"


def test_cli_language_picks_the_default_voice(tmp_path):
    provider, _ = _run(tmp_path, ["--kokoro", "-l", "es"])
    assert provider.call_args.kwargs["voice"] == "ef_dora"


def test_kokoro_chunks_use_their_own_limit(tmp_path):
    text = ("A sentence of about forty characters. " * 100).strip()
    provider, _ = _run(tmp_path, ["--kokoro"], text=text)
    assert provider.call_count > 1
    assert all(len(c.args[0]) <= tts_mod.KOKORO_MAX_CHUNK
               for c in provider.call_args_list)


def test_max_chars_overrides_the_kokoro_default(tmp_path):
    text = ("A sentence of about forty characters. " * 20).strip()
    provider, _ = _run(tmp_path, ["--kokoro", "--max-chars", "200"], text=text)
    assert provider.call_count > 1
    assert all(len(c.args[0]) <= 200 for c in provider.call_args_list)


def test_kokoro_tts_joins_the_pipeline_segments(tmp_path):
    kokoro.load_pipeline.cache_clear()
    one_second = np.full(kokoro.SAMPLE_RATE, 0.1, dtype=np.float32)
    pipeline = MagicMock(return_value=[("a", "a", one_second),
                                       ("b", "b", one_second)])
    out = tmp_path / "out.mp3"
    with patch("tts.kokoro.load_pipeline", return_value=pipeline) as load:
        path = kokoro.kokoro_tts("Hi. There.", voice="ef_dora", language="en",
                                 speech_file_path=str(out))
    load.assert_called_once_with("e")
    pipeline.assert_called_once_with("Hi. There.", voice="ef_dora")
    assert path == str(out)
    assert abs(len(AudioSegment.from_file(path)) - 2000) < 100


def test_kokoro_tts_bytes_returns_an_mp3_without_touching_disk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    one_second = np.full(kokoro.SAMPLE_RATE, 0.1, dtype=np.float32)
    pipeline = MagicMock(return_value=[("a", "a", one_second)])
    with patch("tts.kokoro.load_pipeline", return_value=pipeline):
        data = kokoro.kokoro_tts_bytes("Hi.", voice="af_heart")
    assert abs(len(AudioSegment.from_file(io.BytesIO(data), format="mp3")) - 1000) < 100
    assert list(tmp_path.iterdir()) == []


def test_kokoro_tts_fails_when_no_audio_is_produced(tmp_path):
    with patch("tts.kokoro.load_pipeline", return_value=MagicMock(return_value=[])):
        with pytest.raises(RuntimeError, match="no audio"):
            kokoro.kokoro_tts("...", speech_file_path=str(tmp_path / "x.mp3"))


# --- end to end: real model, skipped unless kokoro is installed ---

needs_kokoro = pytest.mark.skipif(
    importlib.util.find_spec("kokoro") is None,
    reason="needs `pip install kokoro`")


@needs_kokoro
@pytest.mark.parametrize("voice,language,text", [
    ("af_heart", "en", "Hello! This is a short test of the Kokoro voice."),
    ("ef_dora", "es", "Hola, esta es una breve prueba de la voz de Kokoro."),
    ("em_alex", "es", "Buenos días. Esto también es una prueba."),
])
def test_e2e_synthesis(tmp_path, voice, language, text):
    path = kokoro.kokoro_tts(text, voice=voice, language=language,
                             speech_file_path=str(tmp_path / "out.mp3"))
    audio = AudioSegment.from_file(path)
    assert audio.frame_rate == kokoro.SAMPLE_RATE
    assert 1500 < len(audio) < 15000          # a few seconds of speech
    assert audio.rms > 100                    # not silence


@needs_kokoro
def test_e2e_cli_spanish(tmp_path):
    input_file = tmp_path / "in.md"
    input_file.write_text("Hola, ¿qué tal? Esto es una prueba del CLI.")
    out = tmp_path / "out.mp3"
    with patch.object(sys, "argv", ["tts", "--kokoro", "-l", "es",
                                    "-o", str(out), str(input_file)]):
        tts_mod.main()
    final = tmp_path / "out_ef_dora.mp3"
    assert final.exists() and len(AudioSegment.from_file(final)) > 1500
