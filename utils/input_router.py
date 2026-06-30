# utils/input_router.py
# Optimized: removed unused ANN class + torch/numpy imports that ran at startup
# (the ANN model was defined but never actually used for routing — routing is
# purely rule-based via file extension / text presence checks).
# Removing those imports eliminates a ~200 ms cold-import penalty on every run.

INPUT_TYPES = ["text", "voice", "image", "audio", "video", "document"]

_IMAGE_EXTS  = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"})
_VIDEO_EXTS  = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm"})
_AUDIO_EXTS  = frozenset({".mp3", ".wav", ".flac", ".ogg", ".m4a"})
_DOC_EXTS    = frozenset({".pdf", ".txt", ".docx"})


def route_input(user_text="", uploaded_file=None, is_voice=False):
    """
    Rule-based input router.  Returns an ordered, deduplicated list of
    active modality strings for the current turn.
    """
    active = []

    if is_voice:
        active.append("voice")

    if uploaded_file is not None:
        ext = "." + uploaded_file.name.rsplit(".", 1)[-1].lower() if "." in uploaded_file.name else ""
        if ext in _IMAGE_EXTS:
            active.append("image")
        elif ext in _VIDEO_EXTS:
            active.append("video")
        elif ext in _AUDIO_EXTS:
            active.append("audio")
        elif ext in _DOC_EXTS:
            active.append("document")

    if user_text and user_text.strip():
        active.append("text")

    if not active:
        active.append("text")

    return list(dict.fromkeys(active))
