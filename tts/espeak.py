"""Text -> phonemes for Kitten TTS 2 Mini, with nothing but libespeak-ng.

`kittenml` gets here through phonemizer, spaCy, PyTorch and others, which don't
install on Termux. This calls the same libespeak-ng function through ctypes and
applies the same clean-up. The symbol tables come from KittenTTS and misaki
(both Apache-2.0).
"""

import ctypes
import ctypes.util
import functools
import os
import re
import sys

# The Mini's languages. Left out: Japanese (needs its own dictionary) and Hindi
# (needs extra rules).
ESPEAK_VOICES = {
    "en": "en-us", "de": "de", "es": "es", "it": "it", "pt": "pt-br",
    "ru": "ru", "fr": "fr", "da": "da", "fi": "fi", "ko": "ko",
    "nl": "nl", "sv": "sv", "sw": "sw", "tr": "tr",
}
MISSING = ("Kitten needs the espeak-ng library: `pkg install espeak` (Termux), "
           "`apt install libespeak-ng1` (Debian/Ubuntu), `brew install espeak-ng` "
           "(macOS) or `pip install espeakng_loader`")

# Punctuation is kept as it is and only the text in between goes to espeak, which
# would drop it. A . or , between two digits belongs to the number.
MARKS_RE = re.compile(r'((?:\s*(?:[;:!?¡¿—…"«»“”(){}\[\]]|(?<!\d)[.,]|[.,](?!\d)))+\s*)')
LANGUAGE_FLAG_RE = re.compile(r"\([a-z-^]+\)")  # espeak's (en)...(es) switches

# Two-letter sounds -> the single symbols the model was trained with.
TIED = [("a^ɪ", "I"), ("a^ʊ", "W"), ("d^z", "ʣ"), ("d^ʒ", "ʤ"), ("e^ɪ", "A"),
        ("o^ʊ", "O"), ("ə^ʊ", "Q"), ("s^s", "S"), ("t^s", "ʦ"), ("t^ʃ", "ʧ"),
        ("ɔ^ɪ", "Y")]
# English was trained on a dictionary with its own symbols; this is the mapping
# misaki uses for the words that dictionary lacks, longest first.
ENGLISH = [("ʔˌn\u0329", "ʔn"), ("ʔn\u0329", "ʔn"), ("a^ɪ", "I"), ("a^ʊ", "W"),
           ("d^ʒ", "ʤ"), ("e^ɪ", "A"), ("t^ʃ", "ʧ"), ("ɔ^ɪ", "Y"), ("ə^l", "ᵊl"),
           ("ʲo", "jo"), ("ʲə", "jə"), ("ʲ", ""), ("e", "A"), ("ɚ", "əɹ"),
           ("r", "ɹ"), ("x", "k"), ("ç", "k"), ("ɐ", "ə"), ("ɬ", "l"),
           ("\u0303", ""), ("o^ʊ", "O"), ("ɜːɹ", "ɜɹ"), ("ɜː", "ɜɹ"),
           ("ɪə", "iə"), ("ː", ""), ("o", "ɔ"), ("ɾ", "T"), ("ʔ", "t")]
# Symbols the model has no entry for -> the nearest one it has.
FOLD = {"\u032a": "", "\u0329": "", "\u030d": "", "\u032f": "", "ɭ": "l",
        "ɫ": "l", "ɵ": "ø", "ε": "ɛ", "{": "", "}": "", "[": "", "]": "",
        "¿": "", "¡": "", "\u202f": " ", "\u2009": " ", "\t": " ", "«": "",
        "»": "", "‘": "", "’": "", "'": "", "~": "", "·": "", "#": "", "g": "ɡ"}


def _candidates():
    """(library, data path) pairs to try; no data path: the one built in."""
    try:
        import espeakng_loader
        yield espeakng_loader.get_library_path(), espeakng_loader.get_data_path()
    except ImportError:
        pass
    found = ctypes.util.find_library("espeak-ng")
    if found:
        yield found, None
    for folder in (os.path.join(sys.prefix, "lib"), "/opt/homebrew/lib",
                   os.path.join(os.environ.get("PREFIX", "/usr"), "lib")):
        for name in ("libespeak-ng.so", "libespeak-ng.so.1", "libespeak-ng.dylib"):
            path = os.path.join(folder, name)
            if os.path.exists(path):
                yield path, None


@functools.lru_cache(maxsize=1)
def load_library():
    for path, data in _candidates():
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        lib.espeak_Initialize.argtypes = [ctypes.c_int, ctypes.c_int,
                                          ctypes.c_char_p, ctypes.c_int]
        lib.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
        lib.espeak_TextToPhonemes.argtypes = [ctypes.POINTER(ctypes.c_char_p),
                                              ctypes.c_int, ctypes.c_int]
        lib.espeak_TextToPhonemes.restype = ctypes.c_char_p
        # 2: synchronous, plays nothing. 0x8000: don't exit() if data is missing.
        if lib.espeak_Initialize(2, 0, data.encode() if data else None, 0x8000) > 0:
            return lib
    raise RuntimeError(MISSING)


def _ipa(lib, text):
    """IPA of a piece of text without punctuation, two-letter sounds tied with ^."""
    pointer = ctypes.pointer(ctypes.c_char_p(text.encode("utf-8")))
    mode = 0x02 | 1 << 7 | ord("\u0361") << 8  # IPA, with a tie character
    clauses = []
    while pointer.contents.value is not None:
        clause = lib.espeak_TextToPhonemes(pointer, 1, mode)
        if clause:
            clauses.append(clause.decode("utf-8"))
    ipa = " ".join(clauses).replace("\u0361", "^")
    return " ".join(LANGUAGE_FLAG_RE.sub("", ipa).split())


def phonemize(text, language):
    """The phonemes of `text`, in the symbols Kitten TTS 2 Mini was trained on."""
    if language not in ESPEAK_VOICES:
        raise RuntimeError("Kitten here doesn't speak %r; languages: %s"
                           % (language, ", ".join(sorted(ESPEAK_VOICES))))
    lib = load_library()
    if lib.espeak_SetVoiceByName(ESPEAK_VOICES[language].encode()) != 0:
        raise RuntimeError("espeak-ng has no voice for %r" % language)
    text = " ".join(text.split()).replace("«", "“").replace("»", "”")
    pieces = MARKS_RE.split(text)  # text, marks, text, marks, ...
    ps = "".join(p if i % 2 else _ipa(lib, p) for i, p in enumerate(pieces))
    for old, new in (ENGLISH if language == "en" else TIED):
        ps = ps.replace(old, new)
    ps = ps.replace("^", "").replace("-", "")
    for old, new in FOLD.items():
        ps = ps.replace(old, new)
    return ps.strip()
