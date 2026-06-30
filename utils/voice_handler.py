# utils/voice_handler.py
# Optimized:
#   - Whisper model shared with audio_handler via a single module-level cache
#     in audio_handler to avoid loading it twice (whisper-base is ~145 MB).
#   - base64 / io are stdlib; import only what is needed at call time.

import tempfile, os, base64, io

# ── Shared Whisper singleton ──────────────────────────────────────────────────
# We import from audio_handler so both modules always reference the same
# loaded model instance and never pay the load cost twice.

def _get_whisper():
    """Delegate to audio_handler's cached loader to avoid double-loading."""
    from utils.audio_handler import get_whisper
    return get_whisper()


def speech_to_text(audio_bytes: bytes) -> str:
    """Transcribe audio bytes → text using Whisper (shared model cache)."""
    if not audio_bytes:
        return ""
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        model = _get_whisper()
        result = model.transcribe(tmp_path, language="en", fp16=False)
        return result.get("text", "").strip()
    except Exception as e:
        return f"[Transcription error: {e}]"
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                pass


def text_to_speech(text: str, lang: str = "en") -> str:
    """Convert text to base64-encoded MP3 audio."""
    if not text:
        return ""
    try:
        from gtts import gTTS   # lazy — only needed when TTS is requested
        clean = text.replace("*", "").replace("#", "").replace("_", "")[:500]
        tts = gTTS(text=clean, lang=lang, slow=False)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        return base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return ""


def get_audio_html(audio_b64: str) -> str:
    if not audio_b64:
        return ""
    return (
        f'<audio autoplay controls style="width:100%;margin-top:8px">'
        f'<source src="data:audio/mp3;base64,{audio_b64}" type="audio/mp3">'
        f'</audio>'
    )
