from datetime import datetime
import argparse
from pydub import AudioSegment
from dotenv import load_dotenv
from .text_parser import parse_markdown, chunk_text
from .openrouter import (openrouter_tts, model_voices, resolve_voice,
                         supports_style, supports_vocal_tags)
from . import kitten, kokoro, qwen
import importlib.util
import subprocess
import sys
import os
import numpy as np
import requests

try:
    from huggingface_hub.utils import HfHubHTTPError
    from .models import HuggingFaceModelManager
except ImportError:  # only --list-hf-models and --search-hf-models need it
    HuggingFaceModelManager, HfHubHTTPError = None, OSError

load_dotenv()

# Max chars per chunk sent to the TTS provider. OpenRouter fails with
# chunks larger than ~1500 chars, so it uses a smaller limit. Local Qwen3-TTS
# needs ~5 MB of GPU memory per char on top of the 2 GB model, so 120 is safe
# on a 4 GB GPU; raise it with --max-chars on a bigger one. Local Kokoro
# and Kitten split long text themselves, so their limit only bounds each call.
OPENAI_MAX_CHUNK = 4000
OPENROUTER_MAX_CHUNK = 1500
QWEN_MAX_CHUNK = 120
KOKORO_MAX_CHUNK = 1500
KITTEN_MAX_CHUNK = 1500


def get_chunks(text, use_openrouter=False, use_qwen=False, max_length=None,
               use_kokoro=False, use_kitten=False):
    """Split `text` into chunks sized for the active provider (or at most
    `max_length` chars when given)."""
    if not max_length:
        if use_qwen:
            max_length = QWEN_MAX_CHUNK
        elif use_kokoro:
            max_length = KOKORO_MAX_CHUNK
        elif use_kitten:
            max_length = KITTEN_MAX_CHUNK
        elif use_openrouter:
            max_length = OPENROUTER_MAX_CHUNK
        else:
            max_length = OPENAI_MAX_CHUNK
    return chunk_text(text, max_length)


def openai_tts(txt, speech_file_path=None, voice='nova', index=0):
    from openai import OpenAI
    if speech_file_path is None:
        speech_file_path = f"tmp/chunks/tts_{voice}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{index}.mp3"
    client = OpenAI()
    response = client.audio.speech.create(model="tts-1", voice=voice, input=txt)

    response.stream_to_file(speech_file_path)
    return speech_file_path


def google_tts(txt, lang='en', voice='co.uk', index=0):
    from gtts import gTTS
    tts = gTTS(text=txt, lang=lang, tld=voice, slow=False)
    filename = f"tmp/chunks/tts_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{index}.mp3"
    tts.save(filename)
    return filename

def check_install_dependencies():
    missing = []
    for package in ['torch', 'transformers', 'scipy']:
        if importlib.util.find_spec(package) is None:
            missing.append(package)
    
    if missing:
        print(f"Installing required dependencies for local TTS: {', '.join(missing)}")
        try:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install'] + missing)
            return True
        except subprocess.CalledProcessError:
            print("Failed to install dependencies. Please install manually:")
            print(f"pip install {' '.join(missing)}")
            return False
    return True

def local_tts(txt, model_name, index=0):
    wav_filename = f"tmp/chunks/tts_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{index}.wav"
    mp3_filename = f"tmp/chunks/tts_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{index}.mp3"
    
    if not check_install_dependencies():
        raise RuntimeError("Required dependencies not available for local TTS")
    
    try:
        from transformers import pipeline
        from scipy.io import wavfile
        synthesizer = pipeline("text-to-speech", model=model_name)
        result = synthesizer(txt)
        
        # The audio data comes as normalized float32 (-1 to 1)
        audio_array = np.frombuffer(result["audio"], dtype=np.float32)
        
        # Convert to int16 format (required for wav)
        audio_int16 = (audio_array * 32767).astype(np.int16)
        
        # Save as WAV using the correct sampling rate from the model output
        wavfile.write(wav_filename, result["sampling_rate"], audio_int16)
        
        # Convert WAV to MP3
        audio = AudioSegment.from_wav(wav_filename)
        audio.export(mp3_filename, format="mp3")
        
        # Clean up temporary WAV file
        os.remove(wav_filename)
        
        return mp3_filename
    except Exception as e:
        print(f"Error using local model: {str(e)}")
        raise

def list_hf_models(query=None, limit=20):
    """
    List or search for available HuggingFace TTS models.
    
    Args:
        query: Optional search query to filter models
        limit: Maximum number of models to display
    """
    if HuggingFaceModelManager is None:
        print("This needs the huggingface-hub package: pip install huggingface-hub")
        sys.exit(1)
    manager = HuggingFaceModelManager()
    try:
        if query:
            print(f"\nSearching for HuggingFace TTS models matching '{query}'...\n")
            models = manager.search_models(query=query, limit=limit)
        else:
            print(f"\nFetching top {limit} HuggingFace TTS models...\n")
            models = manager.list_tts_models(limit=limit)
        
        if models:
            table = HuggingFaceModelManager.format_models_table(models)
            print(table)
            print(f"\nFound {len(models)} model(s).")
            print(f"\nTo use a model, run:")
            print(f"  python -m tts.tts --local-model --model-name <model_id> <input_file>")
            print(f"\nExample:")
            if models:
                print(f"  python -m tts.tts --local-model --model-name {models[0]['id']} sample.txt")
        else:
            print("No TTS models found.")
            if query:
                print(f"Try a different search query.")
    
    except HfHubHTTPError as e:
        print(f"Error fetching models from HuggingFace: {str(e)}")
        print("Please check your internet connection and try again.")
        sys.exit(1)
    except Exception as e:
        print(f"Unexpected error: {str(e)}")
        sys.exit(1)

def main():
    # Create the arguments parser
    default_output_file = f"tmp/tts_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp3"
    parser = argparse.ArgumentParser(
        description="Takes a markdown file and returns an mp3 file with the tts audio transcription.")
    
    # Add subcommands/special commands
    parser.add_argument('--list-hf-models', action='store_true',
                        help='List available HuggingFace TTS models and exit.')
    parser.add_argument('--search-hf-models', type=str, metavar='QUERY',
                        help='Search for HuggingFace TTS models by keyword and exit.')
    
    parser.add_argument(
        'input_file',
        type=str,
        nargs='?',
        help='The input file to process.')
    parser.add_argument('-v', '--voice', type=str,
                        default='nova',
                        help='The voice. For OpenAI: nova, shimmer, echo, onyx, fable, alloy. For OpenRouter: any voice of the --model catalog (see models/openrouter.json). Defaults to "nova" (OpenAI) or the model default voice (OpenRouter).')
    parser.add_argument('-o', '--output', type=str,
                        default=default_output_file,
                        help='The output file to write to. Defaults to "tmp/tts_yyyymmdd_hhmmss.mp3".')
    parser.add_argument('-d', '--dry-run', action='store_true',
                        help='If true, it will output what would be send to the tts. Defaults to false.')
    parser.add_argument('-g', '--google-tts', action='store_true',
                        help='Use google tts (free but more robotic, you have to specify the language).')
    parser.add_argument('-or', '--openrouter', action='store_true',
                        help='Use OpenRouter TTS (any model from models/openrouter.json).')
    parser.add_argument('--model', type=str,
                        default='kokoro',
                        help='OpenRouter TTS model slug (e.g. kokoro, gemini-3.8-flash, aura-2). Defaults to "kokoro".')
    parser.add_argument('--style', type=str,
                        help='Delivery style for the whole text, e.g. "calm narrator" or "whispering". Only for OpenRouter models that support it (gemini-3.8-flash, gemini-3.8-lite).')
    parser.add_argument('--qwen', action='store_true',
                        help='Use Qwen3-TTS locally (needs `pip install qwen-tts`). -v picks the speaker (Ryan, Aiden, Vivian, Serena, Uncle_Fu, Dylan, Eric, Ono_Anna, Sohee), -l the language.')
    parser.add_argument('--kokoro', action='store_true',
                        help='Use Kokoro-82M locally (needs `pip install kokoro`). -v picks the voice (af_heart, bf_emma, ef_dora, em_alex, ...); -l picks a default voice by language.')
    parser.add_argument('--kitten', action='store_true',
                        help='Use Kitten TTS 2 Mini locally, CPU only (needs onnxruntime and espeak-ng). -v picks the voice (Lucia, Carmen, Javier, Diego, Eleanor, ...); -l picks the language, with its default voice.')
    parser.add_argument('--max-chars', type=int, metavar='N',
                        help='Max characters per chunk, overriding the provider default (4000 OpenAI/Google, 1500 OpenRouter/Kokoro/Kitten, 120 Qwen).')
    parser.add_argument('--qwen-model', type=str,
                        default=qwen.DEFAULT_MODEL,
                        help='Qwen3-TTS CustomVoice model. Defaults to "%(default)s".')
    parser.add_argument('-l', '--language', type=str,
                        default='en',
                        help='The language to use with google tts, Qwen3-TTS (en, es, fr, de, it, pt, ru, zh, ja, ko), Kokoro (en, es, fr, hi, it, ja, pt, zh) and Kitten (en, es, fr, de, it, pt, ru, da, fi, ko, nl, sv, sw, tr). Defaults to "en".')
    parser.add_argument('--local-model', action='store_true',
                      help='Use a local HuggingFace model for TTS.')
    parser.add_argument('--model-name', type=str,
                      default='facebook/mms-tts-eng',
                      help='HuggingFace model name to use for local TTS. Default: facebook/mms-tts-eng')

    # Parse the arguments
    args = parser.parse_args()
    
    # Handle special commands
    if args.list_hf_models:
        list_hf_models()
        sys.exit(0)
    
    if args.search_hf_models:
        list_hf_models(query=args.search_hf_models)
        sys.exit(0)
    
    # Require input file for normal operation
    if not args.input_file:
        parser.print_help()
        sys.exit(1)

    if args.style and not (args.openrouter and supports_style(args.model)):
        parser.error('--style needs -or and a model that supports it '
                     '(gemini-3.8-flash, gemini-3.8-lite)')

    with open(args.input_file, 'r') as f:
        text = f.read()
    # Expressive models act on inline tags like <sigh>; keep them for those.
    keep_tags = args.openrouter and supports_vocal_tags(args.model)
    text = parse_markdown(text, keep_vocal_tags=keep_tags)
    chunks = get_chunks(text, args.openrouter, args.qwen, args.max_chars,
                        args.kokoro, args.kitten)
    if args.dry_run:
        print(chunks)
    else:
        index = 0
        audio_chunks = []
        for chunk in chunks:
            print(f"Processing chunk {index} of {len(chunks)}, please wait...")
            if args.local_model:
                chunk_file_path = local_tts(chunk, args.model_name, index)
            elif args.qwen:
                args.voice = qwen.resolve_speaker(args.voice)
                chunk_file_path = qwen.qwen_tts(
                    chunk, model_name=args.qwen_model, voice=args.voice,
                    language=args.language, index=index)
            elif args.kokoro:
                args.voice, _ = kokoro.resolve_voice(args.voice, args.language)
                chunk_file_path = kokoro.kokoro_tts(
                    chunk, voice=args.voice, language=args.language,
                    index=index)
            elif args.kitten:
                args.voice, args.language = kitten.resolve_voice(
                    args.voice, args.language)
                chunk_file_path = kitten.kitten_tts(
                    chunk, voice=args.voice, language=args.language,
                    index=index)
            elif args.google_tts:
                if args.voice == 'nova':
                    args.voice = 'co.uk'
                chunk_file_path = google_tts(chunk, voice=args.voice, index=index, lang=args.language)
            elif args.openrouter:
                args.voice = resolve_voice(args.model, args.voice)
                chunk_file_path = openrouter_tts(
                    txt=chunk, model=args.model, voice=args.voice,
                    speech_file_path=f"tmp/chunks/or_{args.model}_{index}.mp3", index=index,
                    style=args.style)
            else:
                chunk_file_path = openai_tts(txt=chunk, voice=args.voice, index=index)
            audio_chunks.append(chunk_file_path)
            index += 1
        if not args.local_model:
            # The voice is only final here (resolved/defaulted per provider);
            # local models have no voice, so no suffix.
            args.output = args.output.replace(".mp3", f"_{args.voice}.mp3")
        combine_chunks(audio_chunks, args.output)
        print(f"Done. Output file: {args.output}")

def combine_chunks(chunks, outputFile):
    combined = AudioSegment.empty()
    for chunk in chunks:
        audio = AudioSegment.from_file(chunk)
        combined += audio
    
    # Export the result
    combined.export(outputFile, format="mp3")

if __name__ == '__main__':
    main()
