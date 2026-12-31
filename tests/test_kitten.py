"""Kitten provider: voices, phonemes, synthesis with a fake model, CLI wiring
and (when the model is downloaded) real synthesis."""

import io
import os
import subprocess
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from pydub import AudioSegment

from tts import espeak, kitten
from tts import tts as tts_mod

CONFIG = {
    "languages": {"en": {"model_file": "m.onnx", "voices": "voices_en.npz"},
                  "es": {"model_file": "m.onnx", "voices": "voices_es.npz"}},
    "voices": {"en": [{"key": "eleanor", "name": "Eleanor"}],
               "es": [{"key": "lucia", "name": "Lucia"},
                      {"key": "diego", "name": "Diego"},
                      {"key": "eleanor", "name": "Eleanor"}],
               "ja": [{"key": "yuki", "name": "Yuki"}]},
}
VOCAB = {c: i + 20 for i, c in enumerate("abcdefghijklmnopqrstuvwxyz ,.ˈ")}


@pytest.fixture
def model():
    """The model's files replaced: 600 samples per token, one frame each."""
    def run(_, inputs):
        n = inputs["input_ids"].shape[1]
        return np.full(n * 600, 0.1, np.float32), np.ones(n, np.int64)
    session = MagicMock()
    session.run.side_effect = run
    files = {"config.json": CONFIG, "vocab.json": VOCAB}
    with patch("tts.kitten.load_json", side_effect=files.__getitem__), \
            patch("tts.kitten.load_session", return_value=session), \
            patch("tts.kitten.load_voice",
                  return_value=np.zeros((510, 256), np.float32)) as voice:
        session.voice = voice
        yield session


def has_espeak():
    try:
        return bool(espeak.load_library())
    except RuntimeError:
        return False


needs_espeak = pytest.mark.skipif(not has_espeak(), reason=espeak.MISSING)


@pytest.mark.parametrize("voice,language,expected", [
    ("nova", "en", ("Eleanor", "en")),      # the CLI's OpenAI default
    ("nova", "ES", ("Lucia", "es")),
    (None, "es", ("Lucia", "es")),
    ("diego", "en", ("Diego", "es")),       # brings its own language
    ("Eleanor", "es", ("Eleanor", "es")),   # an English voice in Spanish
])
def test_resolve_voice(model, voice, language, expected):
    assert kitten.resolve_voice(voice, language) == expected


@pytest.mark.parametrize("language", ["ja", "xx"])
def test_unsupported_language(model, language):
    with pytest.raises(RuntimeError, match="doesn't speak"):
        kitten.resolve_voice("nova", language)


# Expected values: the output of KittenTTS 0.9.9's own front end.
ESPEAK_CASES = [
    ("es", "Hola, ¿qué tal? Esto es una prueba.",
     "ˈola, kˈe tˈal? ˈesto ˈes ˈuna pɾuˈeβa."),
    ("es", "Cuesta 19,99 euros (más o menos).",
     "kwˈesta ðjˌɛθinwˈeβe kˌoma noβˌɛntainwˈeβe ˈeʊɾos (mˈas o mˈenos)."),
    ("es", "Dijo: «no lo sé»... y se fue.",
     "dˈixo: “nˈo lo sˈe”... i se fwˈe."),
    ("es", "Me gusta el software open source.",
     "me ɣˈusta el sˈoftweɾ ˈopen sˈowɾθe."),
    ("de", "Der Zug fährt um 7:15 Uhr ab.",
     "dɛɾ ʦˈuːk fˈɛːɾt ʊm zˈiːbən:fˈʏnfʦeːn ˈuːɾ ˈap."),
    ("it", "Buongiorno, come stai?",
     "bʊonʤˈɔrno, kˌome stˈaj?"),
]


@needs_espeak
@pytest.mark.parametrize("language,text,expected", ESPEAK_CASES)
def test_phonemes_match_the_official_package(language, text, expected):
    assert espeak.phonemize(text, language) == expected


@needs_espeak
def test_long_text_is_split_without_losing_anything():
    text = "Esta es una frase bastante normal. " * 40 + "palabra " * 120
    pieces = kitten.split_phonemes(text, "es")
    assert len(pieces) > 1
    assert all(0 < len(p) <= kitten.MAX_PHONEMES for p in pieces)
    assert sum(p.count("fɾˈase") for p in pieces) == 40
    assert sum(p.count("palˈaβɾa") for p in pieces) == 120


def test_synthesis_sends_tokens_and_joins_the_pieces(model):
    with patch("tts.kitten.split_phonemes", return_value=["ab(", "c☃"]):
        data = kitten.kitten_tts_bytes("x", voice="Diego")
    model.voice.assert_called_once_with("es", "diego")
    sent = [c.args[1]["input_ids"].tolist() for c in model.run.call_args_list]
    a, b, c, comma = (VOCAB[x] for x in "abc,")
    assert sent == [[[0, a, b, comma, 10, 0]], [[0, c, 10, 0]]]
    seconds = (6 + 4) * 600 / 24000 + kitten.GAP_SECONDS
    audio = AudioSegment.from_file(io.BytesIO(data), format="mp3")
    assert abs(audio.duration_seconds - seconds) < 0.1


def test_no_audio_is_an_error(model):
    with patch("tts.kitten.split_phonemes", return_value=[]):
        with pytest.raises(RuntimeError, match="no audio"):
            kitten.kitten_tts("...", language="es")


def test_download_is_cached_and_never_left_half_done(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    response = MagicMock(headers={"Content-Length": "6"})
    response.__enter__.return_value = response
    response.iter_content.return_value = [b"abc"]
    with patch("requests.get", return_value=response) as get:
        with pytest.raises(RuntimeError, match="cut short"):
            kitten.fetch("m.onnx")
        response.iter_content.return_value = [b"abc", b"def"]
        path = kitten.fetch("m.onnx")
        assert kitten.fetch("m.onnx") == path
    assert get.call_count == 2
    with open(path, "rb") as f:
        assert f.read() == b"abcdef"


def test_cli(model, tmp_path):
    input_file = tmp_path / "input.md"
    input_file.write_text("Hola. " * 600)
    argv = ["tts", "--kitten", "-l", "es", "-o", "out.mp3", str(input_file)]
    with patch.object(sys, "argv", argv), \
            patch("tts.tts.combine_chunks") as combine, \
            patch("tts.tts.kitten.kitten_tts", return_value="c.mp3") as provider:
        tts_mod.main()
    assert provider.call_count > 1
    assert all(len(c.args[0]) <= tts_mod.KITTEN_MAX_CHUNK
               for c in provider.call_args_list)
    assert provider.call_args.kwargs["voice"] == "Lucia"
    assert provider.call_args.kwargs["language"] == "es"
    assert combine.call_args.args[1] == "out_Lucia.mp3"


def test_cli_starts_without_the_other_providers_packages():
    code = ("import sys\n"
            "for m in ('openai', 'gtts', 'huggingface_hub', 'torch'):\n"
            "    sys.modules[m] = None\n"
            "from tts import tts\n"
            "sys.argv = ['tts', '--kitten', '--dry-run', 'sample.txt']\n"
            "tts.main()\n")
    subprocess.run([sys.executable, "-c", code], check=True,
                   cwd=os.path.dirname(os.path.dirname(__file__)))


@pytest.mark.skipif(
    not os.path.exists(os.path.join(kitten.cache_dir(), "config.json")),
    reason="needs the model: run --kitten once")
@pytest.mark.parametrize("voice,language", [("Lucia", "es"), ("Eleanor", "en")])
def test_e2e_synthesis(tmp_path, voice, language):
    text = {"es": "Hola, esta es una breve prueba.", "en": "This is a short test."}
    path = kitten.kitten_tts(text[language], voice=voice, language=language,
                             speech_file_path=str(tmp_path / "out.mp3"))
    audio = AudioSegment.from_file(path)
    assert 1000 < len(audio) < 10000
    assert audio.rms > 100
