"""Local Kokoro-82M provider (hexgrad `kokoro` package).

Needs `pip install kokoro` (it bundles espeak-ng). Weights and voices are
fetched from hexgrad/Kokoro-82M on first use. Imports are lazy so the rest of
the CLI works without it.
"""

import functools
import importlib.util
import io
import os
import re
import threading
from datetime import datetime

SAMPLE_RATE = 24000
DEFAULT_VOICE = "af_heart"
# Kokoro's language code is the first letter of the voice name (af_heart ->
# "a"). -l (ISO) picks the code, and its default voice, when -v isn't a
# Kokoro voice.
LANG_CODES = {"en": "a", "es": "e", "fr": "f", "hi": "h", "it": "i",
              "ja": "j", "pt": "p", "zh": "z"}
DEFAULT_VOICES = {"a": "af_heart", "b": "bf_emma", "e": "ef_dora",
                  "f": "ff_siwis", "h": "hf_alpha", "i": "if_sara",
                  "j": "jf_alpha", "p": "pf_dora", "z": "zf_xiaobei"}
VOICE_RE = re.compile(r"^[abefhijpz][fm]_\w+$")
# KPipeline isn't thread-safe: callers that synthesize from several threads
# (a web server) take turns.
_lock = threading.Lock()


def is_installed():
    """True when the `kokoro` package can be imported (not that it works:
    the weights are downloaded on first use)."""
    return importlib.util.find_spec("kokoro") is not None


def resolve_voice(voice, language="en"):
    """Returns (voice, lang_code). A Kokoro-looking voice wins (ef_dora ->
    "e"); anything else (e.g. the CLI's OpenAI default "nova") falls back to
    the default voice for `language`."""
    if voice and VOICE_RE.match(voice):
        return voice, voice[0]
    code = LANG_CODES.get((language or "en").lower(), "a")
    return DEFAULT_VOICES[code], code


@functools.lru_cache(maxsize=None)
def load_pipeline(lang_code):
    """One KPipeline per language, loaded once per process (GPU if available)."""
    try:
        from kokoro import KPipeline
    except ImportError:
        raise RuntimeError(
            "Kokoro needs the kokoro package: pip install kokoro")
    return KPipeline(lang_code=lang_code, repo_id="hexgrad/Kokoro-82M")


def kokoro_tts_bytes(txt, voice=DEFAULT_VOICE, language="en"):
    """Synthesizes `txt` locally with Kokoro and returns mp3 bytes, without
    touching disk."""
    import numpy as np
    from pydub import AudioSegment

    voice, lang_code = resolve_voice(voice, language)
    with _lock:
        pipeline = load_pipeline(lang_code)
        # The pipeline splits long text itself (~510 tokens) and yields one
        # float32 24 kHz segment per piece.
        parts = [np.asarray(audio)
                 for _, _, audio in pipeline(txt, voice=voice)]
    if not parts:
        raise RuntimeError("Kokoro produced no audio for: %r" % txt[:60])
    pcm = (np.clip(np.concatenate(parts), -1, 1) * 32767).astype(np.int16)
    segment = AudioSegment(pcm.tobytes(), frame_rate=SAMPLE_RATE,
                           sample_width=2, channels=1)
    out = io.BytesIO()
    segment.export(out, format="mp3")
    return out.getvalue()


def kokoro_tts(txt, voice=DEFAULT_VOICE, language="en", index=0,
               speech_file_path=None):
    """Like kokoro_tts_bytes, but saves an mp3. Returns the path."""
    audio = kokoro_tts_bytes(txt, voice=voice, language=language)
    if not speech_file_path:
        speech_file_path = "tmp/chunks/tts_kokoro_%s_%d.mp3" % (
            datetime.now().strftime("%Y%m%d_%H%M%S"), index)
    os.makedirs(os.path.dirname(speech_file_path) or ".", exist_ok=True)
    with open(speech_file_path, "wb") as f:
        f.write(audio)
    return speech_file_path
