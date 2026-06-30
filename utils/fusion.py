# utils/fusion.py
# Fixed: each modality now calls its own dedicated prompt builder in
# text_handler instead of dumping raw context strings into generate_text_response.
# This gives Flan-T5 a clean, focused instruction for every input type.

from utils.text_handler import (
    generate_text_response,
    generate_image_response,
    generate_audio_response,
    generate_video_response,
    generate_document_response,
)
from utils.document_handler import query_document, is_document_loaded


def fuse_and_respond(
    user_text: str = "",
    active_types: list = None,
    image_result: dict = None,
    audio_result: dict = None,
    video_result: dict = None,
    document_result: dict = None,
    voice_transcript: str = ""
) -> str:
    if active_types is None:
        active_types = ["text"]

    question = user_text or voice_transcript or ""

    # ── Image ─────────────────────────────────────────────────────────────────
    if "image" in active_types and image_result and image_result.get("success"):
        return generate_image_response(
            caption      = image_result.get("caption", ""),
            vqa_answer   = image_result.get("vqa_answer", ""),
            width        = image_result.get("width", 0),
            height       = image_result.get("height", 0),
            user_question= question
        )

    # ── Audio ─────────────────────────────────────────────────────────────────
    if "audio" in active_types and audio_result and audio_result.get("success"):
        return generate_audio_response(
            transcript      = audio_result.get("transcript", ""),
            sentiment       = audio_result.get("sentiment", "NEUTRAL"),
            sentiment_score = audio_result.get("sentiment_score", 0.5),
            prosody         = audio_result.get("prosody", {}),
            user_question   = question
        )

    # ── Video ─────────────────────────────────────────────────────────────────
    if "video" in active_types and video_result and video_result.get("success"):
        return generate_video_response(
            caption      = video_result.get("caption", ""),
            summary      = video_result.get("summary", ""),
            video_info   = video_result.get("video_info", {}),
            user_question= question
        )

    # ── Document (RAG) ────────────────────────────────────────────────────────
    if "document" in active_types and question and is_document_loaded():
        doc_query = query_document(question, k=3)
        doc_name  = doc_query.get("doc_name", "document")
        pages     = document_result.get("page_count", 0) if document_result else 0
        return generate_document_response(
            doc_context  = doc_query.get("context", ""),
            doc_name     = doc_name,
            page_count   = pages,
            user_question= question
        )

    # ── Text / Voice ──────────────────────────────────────────────────────────
    if not question:
        question = "Hello! How can I help you?"
    return generate_text_response(user_text=question)


def build_modality_summary(
    active_types: list,
    image_result: dict = None,
    audio_result: dict = None,
    video_result: dict = None,
    document_result: dict = None
) -> str:
    parts = []

    if "image" in active_types and image_result:
        caption = image_result.get("caption", "")
        if caption:
            parts.append(f"🖼️ **Image:** {caption}")

    if "audio" in active_types and audio_result:
        transcript = audio_result.get("transcript", "")
        sentiment  = audio_result.get("sentiment", "")
        if transcript:
            short = transcript[:100] + ("…" if len(transcript) > 100 else "")
            parts.append(f"🎵 **Audio transcript:** _{short}_")
        if sentiment:
            parts.append(f"   Sentiment: {sentiment}")

    if "video" in active_types and video_result:
        summary = video_result.get("summary", "")
        if summary:
            parts.append(f"🎬 **Video:** {summary[:150]}")

    if "document" in active_types and document_result:
        doc_name = document_result.get("doc_name", "")
        pages    = document_result.get("page_count", 0)
        if doc_name:
            parts.append(f"📄 **Document:** {doc_name} ({pages} pages indexed)")

    return "\n\n".join(parts)
