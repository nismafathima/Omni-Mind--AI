# utils/audio_handler.py
# Optimized:
#   - Whisper and DistilBERT models cached as module-level singletons (unchanged
#     logic, but now explicitly documented as the source-of-truth for both
#     audio_handler AND voice_handler to prevent double-loading).
#   - numpy, io, tempfile, os are the only top-level imports; all heavy libs
#     are deferred to first use inside the getter functions.
#   - _get_audio_duration_and_rms uses BytesIO directly; no extra copies.

import numpy as np
import tempfile, os, io

_whisper_model   = None
_sentiment_pipe  = None


def get_whisper():
    """Shared Whisper singleton — also used by voice_handler."""
    global _whisper_model
    if _whisper_model is None:
        import whisper  # deferred heavy import
        _whisper_model = whisper.load_model("base")
    return _whisper_model


def get_sentiment():
    global _sentiment_pipe
    if _sentiment_pipe is None:
        from transformers import pipeline  # deferred heavy import
        _sentiment_pipe = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            device=-1
        )
    return _sentiment_pipe


def _get_audio_duration_and_rms(audio_bytes: bytes, suffix: str):
    """Get audio stats; tries soundfile first, then wave stdlib."""
    try:
        import soundfile as sf
        buf = io.BytesIO(audio_bytes)
        data, sr = sf.read(buf)
        if data.ndim > 1:
            data = data.mean(axis=1)
        duration = len(data) / sr
        rms = float(np.sqrt(np.mean(data ** 2))) if len(data) > 0 else 0.0
        return duration, rms
    except Exception:
        pass

    try:
        import wave
        if suffix == ".wav":
            buf = io.BytesIO(audio_bytes)
            with wave.open(buf) as wf:
                frames = wf.getnframes()
                sr = wf.getframerate()
                duration = frames / sr if sr > 0 else 0
                raw = np.frombuffer(wf.readframes(frames), dtype=np.int16)
                rms = float(np.sqrt(np.mean(raw.astype(float) ** 2))) / 32768
                return duration, rms
    except Exception:
        pass

    return 0.0, 0.0


def analyze_audio(audio_bytes: bytes, filename: str = "") -> dict:
    """
    Full audio analysis:
    1. Whisper transcription
    2. Sentiment analysis
    3. Prosody (energy, pace)
    """
    suffix = ".wav"
    if filename:
        ext = os.path.splitext(filename)[-1].lower()
        if ext in {".mp3", ".flac", ".ogg", ".m4a", ".wav", ".webm"}:
            suffix = ext

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        # Transcribe
        model = get_whisper()
        whisper_result = model.transcribe(tmp_path, language="en", fp16=False)
        transcript        = whisper_result.get("text", "").strip()
        detected_language = whisper_result.get("language", "en")

        # Prosody
        duration, rms = _get_audio_duration_and_rms(audio_bytes, suffix)
        word_count = len(transcript.split()) if transcript else 0
        wpm = (word_count / duration * 60) if duration > 0 else 0
        energy_level   = "high" if rms > 0.06 else ("medium" if rms > 0.02 else "low")
        speaking_speed = "fast" if wpm > 180 else ("slow" if wpm < 100 else "normal")

        prosody = {
            "duration_seconds": round(duration, 1),
            "words_per_minute": round(wpm, 1),
            "energy_level":     energy_level,
            "speaking_speed":   speaking_speed,
            "word_count":       word_count
        }

        # Sentiment (only when there is something to analyse)
        sentiment_result = {"label": "NEUTRAL", "score": 0.5}
        if transcript:
            try:
                s = get_sentiment()(transcript[:512])[0]
                sentiment_result = s
            except Exception:
                pass

        context = (
            f"Audio transcript: '{transcript}'. "
            f"Sentiment: {sentiment_result['label']} ({sentiment_result['score']:.0%}). "
            f"Speaking pace: {prosody['speaking_speed']}. "
            f"Energy level: {prosody['energy_level']}. "
            f"Duration: {prosody['duration_seconds']} seconds."
        )

        return {
            "transcript":       transcript,
            "language":         detected_language,
            "sentiment":        sentiment_result["label"],
            "sentiment_score":  sentiment_result["score"],
            "prosody":          prosody,
            "context_for_llm":  context,
            "success":          True
        }

    except Exception as e:
        return {
            "transcript": "", "language": "unknown",
            "sentiment": "NEUTRAL", "sentiment_score": 0.5,
            "prosody": {"duration_seconds": 0, "words_per_minute": 0,
                        "energy_level": "unknown", "speaking_speed": "unknown",
                        "word_count": 0},
            "context_for_llm": f"Audio processing failed: {str(e)}",
            "success": False, "error": str(e)
        }
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
