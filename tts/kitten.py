"""Local Kitten TTS 2 Mini provider: 82M parameters, 14 languages, CPU only.

Runs the ONNX model directly, without the `kittenml` package (which needs
PyTorch, spaCy, ...), so it also works on Termux. Needs `onnxruntime` and the
espeak-ng library. The model (83 MB) and voices are downloaded from Hugging
Face on first use. Synthesis follows KittenTTS's own code (Apache-2.0).
"""

import functools
import io
import json
import os
import re
from datetime import datetime

from . import espeak

REPO_URL = "https://huggingface.co/KittenML/kitten-tts-2-mini/resolve/main/"
SAMPLE_RATE = 24000
MAX_PHONEMES = 350      # longest input the model was trained on
END_TOKEN = 10
GAP_SECONDS = 0.15      # silence between pieces
SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")


def cache_dir():
    base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(base, "tts", "kitten-tts-2-mini")


def fetch(name):
    """Local path of a file of the model, downloading it the first time."""
    import requests

    path = os.path.join(cache_dir(), name)
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    print("Downloading %s..." % name)
    part = path + ".part"
    with requests.get(REPO_URL + name, stream=True, timeout=60) as response:
        response.raise_for_status()
        size = 0
        with open(part, "wb") as f:
            for block in response.iter_content(1 << 20):
                size += f.write(block)
        expected = response.headers.get("Content-Length")
        encoded = response.headers.get("Content-Encoding")
    if expected and not encoded and size != int(expected):
        raise RuntimeError("The download of %s was cut short, try again" % name)
    os.replace(part, path)
    return path


@functools.lru_cache(maxsize=None)
def load_json(name):
    with open(fetch(name), encoding="utf-8") as f:
        return json.load(f)


@functools.lru_cache(maxsize=1)
def load_session():
    # Official ONNX Runtime builds send usage data to Microsoft unless told not to.
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
    try:
        import onnxruntime
    except ImportError:
        raise RuntimeError("Kitten needs onnxruntime: `pkg install "
                           "python-onnxruntime` (Termux) or `pip install onnxruntime`")
    config = load_json("config.json")
    return onnxruntime.InferenceSession(
        fetch(config["languages"]["en"]["model_file"]),  # one model for all
        providers=["CPUExecutionProvider"])


@functools.lru_cache(maxsize=None)
def load_voice(language, key):
    """The voice's style vectors, one per input length."""
    import numpy as np

    with np.load(fetch(load_json("config.json")["languages"][language]["voices"])) as pack:
        return pack[key].astype(np.float32)


def resolve_voice(voice, language="en"):
    """Returns (voice name, language). A voice of `language` is used as it is;
    a voice only other languages have brings its own (Lucia -> "es"); anything
    else (e.g. the CLI's OpenAI default "nova") gives the first voice of
    `language`."""
    voices = {code: [v["name"] for v in vs]
              for code, vs in load_json("config.json")["voices"].items()
              if code in espeak.ESPEAK_VOICES}
    language = (language or "en").lower()
    if language not in voices:
        raise RuntimeError("Kitten here doesn't speak %r; languages: %s"
                           % (language, ", ".join(sorted(voices))))
    for code in [language] + [c for c in voices if c != language]:
        for name in voices[code]:
            if voice and name.lower() == voice.lower():
                return name, code
    return voices[language][0], language


def split_phonemes(text, language):
    """Phonemes of `text` in pieces the model can take, cut at sentence ends
    (or at spaces, in a very long sentence)."""
    whole = espeak.phonemize(text, language)
    if len(whole) <= MAX_PHONEMES:
        return [whole] if whole else []
    pieces = [""]
    for sentence in SENTENCE_END.split(text):
        ps = espeak.phonemize(sentence, language)
        while ps:
            cut = len(ps)
            if cut > MAX_PHONEMES:
                cut = ps.rfind(" ", 1, MAX_PHONEMES)
                cut = cut if cut > 0 else MAX_PHONEMES
            head, ps = ps[:cut], ps[cut:].strip()
            if pieces[-1] and len(pieces[-1]) + 1 + len(head) > MAX_PHONEMES:
                pieces.append(head)
            else:
                pieces[-1] = (pieces[-1] + " " + head).strip()
    return [p for p in pieces if p]


def synthesize_piece(phonemes, style, first=True):
    """float32 samples of one piece."""
    import numpy as np

    vocab = load_json("vocab.json")
    phonemes = phonemes.replace("(", ",").replace(")", ",")
    tokens = [0] + [vocab[c] for c in phonemes if c in vocab] + [END_TOKEN, 0]
    wave, durations = load_session().run(None, {
        "input_ids": np.array([tokens], dtype=np.int64),
        "style": style[min(len(tokens) - 1, len(style) - 1)][None],
        "speed": np.array([1.0], dtype=np.float32)})
    wave = np.clip(np.asarray(wave, dtype=np.float32), -1, 1)
    # Cut the end marker's sound and, after the first piece, the opening pause.
    frame = max(1, round(len(wave) / max(int(durations.sum()), 1)))
    start = 0 if first else max(0, int(durations[0]) - 1) * frame
    end = len(wave) - max(0, int(durations[-1]) - 1) * frame
    if end - start > frame:
        wave = wave[start:end].copy()
    fade = min(120, len(wave) // 8)  # 5 ms, avoids clicks
    if fade:
        wave[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        wave[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    return wave


def kitten_tts_bytes(txt, voice=None, language="en"):
    """Synthesizes `txt` locally with Kitten and returns mp3 bytes, without
    writing audio to disk."""
    import numpy as np
    from pydub import AudioSegment

    voice, language = resolve_voice(voice, language)
    keys = {v["name"]: v["key"] for v in load_json("config.json")["voices"][language]}
    style = load_voice(language, keys[voice])
    gap = np.zeros(int(GAP_SECONDS * SAMPLE_RATE), dtype=np.float32)
    parts = []
    for i, phonemes in enumerate(split_phonemes(txt, language)):
        parts += [gap] * (i > 0) + [synthesize_piece(phonemes, style, first=i == 0)]
    if not parts:
        raise RuntimeError("Kitten produced no audio for: %r" % txt[:60])
    pcm = (np.concatenate(parts) * 32767).astype(np.int16)
    out = io.BytesIO()
    AudioSegment(pcm.tobytes(), frame_rate=SAMPLE_RATE, sample_width=2,
                 channels=1).export(out, format="mp3")
    return out.getvalue()


def kitten_tts(txt, voice=None, language="en", index=0, speech_file_path=None):
    """Like kitten_tts_bytes, but saves an mp3. Returns the path."""
    audio = kitten_tts_bytes(txt, voice=voice, language=language)
    if not speech_file_path:
        speech_file_path = "tmp/chunks/tts_kitten_%s_%d.mp3" % (
            datetime.now().strftime("%Y%m%d_%H%M%S"), index)
    os.makedirs(os.path.dirname(speech_file_path) or ".", exist_ok=True)
    with open(speech_file_path, "wb") as f:
        f.write(audio)
    return speech_file_path
