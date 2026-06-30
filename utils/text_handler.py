# utils/text_handler.py
# Fixed: Flan-T5 seq2seq prompt format — clean Q&A style, no role echoing.
# Added: per-modality prompt builders so image/audio/video/doc each get
#        a natural instruction rather than a raw context dump.

_llm_model     = None
_llm_tokenizer = None
_memory        = None


def _get_memory():
    global _memory
    if _memory is None:
        try:
            from langchain.memory import ConversationBufferWindowMemory
            _memory = ConversationBufferWindowMemory(k=6, return_messages=False)
        except Exception:
            _memory = None
    return _memory


def get_llm():
    """
    Load Flan-T5 model + tokenizer directly instead of via pipeline().
    Some transformers builds don't register 'text2text-generation' in the
    pipeline task registry (seen as 'Unknown task' errors) — loading the
    model class directly sidesteps that registry entirely and always works.
    """
    global _llm_model, _llm_tokenizer
    if _llm_model is None:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        _llm_tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
        _llm_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
        _llm_model.eval()
    return _llm_model, _llm_tokenizer


def get_memory_context() -> str:
    mem = _get_memory()
    if mem is None:
        return ""
    try:
        return mem.load_memory_variables({}).get("history", "")
    except Exception:
        return ""


def save_to_memory(user_input: str, ai_response: str):
    mem = _get_memory()
    if mem is None:
        return
    try:
        mem.save_context({"input": user_input}, {"output": ai_response})
    except Exception:
        pass


def _clean(text: str) -> str:
    """Strip any prompt echo from the model output."""
    text = text.strip()
    for prefix in [
        "You are OmniMind", "OmniMind:", "Assistant:",
        "Answer:", "A:", "Q:", "Context:",
    ]:
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):].lstrip(":. \n")
    return text.strip() or "I'm not sure — could you rephrase that?"


def _run(prompt: str) -> str:
    """Call the LLM directly via model.generate() and clean the output."""
    import torch
    model, tokenizer = get_llm()
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )
    text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return _clean(text)


def _history_block() -> str:
    h = get_memory_context().strip()
    if not h:
        return ""
    lines = h.splitlines()
    return "\n".join(lines[-6:]) + "\n"


# ── Public entry points ────────────────────────────────────────────────────────

def generate_text_response(user_text: str, extra_context: str = "") -> str:
    """Plain text / voice chat."""
    if not user_text:
        user_text = "Hello!"
    try:
        history = _history_block()
        ctx = f"Additional context: {extra_context}\n" if extra_context else ""
        prompt = (
            f"Answer the question helpfully and conversationally.\n"
            f"{history}"
            f"{ctx}"
            f"Question: {user_text}\n"
            f"Answer:"
        )
        response = _run(prompt)
        save_to_memory(user_text, response)
        return response
    except Exception as e:
        return f"Error generating response: {e}"


def generate_image_response(caption: str, vqa_answer: str,
                            width: int, height: int,
                            user_question: str = "") -> str:
    """Response grounded in image analysis."""
    try:
        if user_question and vqa_answer:
            prompt = (
                f"The user uploaded an image and asked: '{user_question}'\n"
                f"The image shows: {caption}\n"
                f"The direct answer to the question is: {vqa_answer}\n"
                f"Write a helpful, natural reply to the user about what you see "
                f"in the image and answer their question.\nReply:"
            )
        else:
            prompt = (
                f"The user uploaded an image.\n"
                f"The image shows: {caption}\n"
                f"Image size: {width}x{height} pixels.\n"
                f"Describe what you see in the image in a helpful, friendly way.\nReply:"
            )
        response = _run(prompt)
        save_to_memory(user_question or "Analyze this image.", response)
        return response
    except Exception as e:
        return f"Error analyzing image: {e}"


def generate_audio_response(transcript: str, sentiment: str,
                            sentiment_score: float, prosody: dict,
                            user_question: str = "") -> str:
    """Response grounded in audio transcription + prosody."""
    try:
        duration  = prosody.get("duration_seconds", 0)
        speed     = prosody.get("speaking_speed", "normal")
        energy    = prosody.get("energy_level", "medium")

        if not transcript:
            return ("I couldn't transcribe any speech from the audio. "
                    "Please try again with a clearer recording.")

        if user_question:
            prompt = (
                f"The user uploaded an audio file and asked: '{user_question}'\n"
                f"The audio transcript is: '{transcript}'\n"
                f"The speaker's tone is {sentiment.lower()} and their pace is {speed}.\n"
                f"Answer the user's question about this audio.\nReply:"
            )
        else:
            prompt = (
                f"The user uploaded an audio recording.\n"
                f"Transcript: '{transcript}'\n"
                f"Sentiment: {sentiment} ({sentiment_score:.0%} confidence). "
                f"Speaking pace: {speed}. Energy: {energy}. Duration: {duration}s.\n"
                f"Summarize what was said and share any interesting observations "
                f"about the tone and delivery.\nReply:"
            )
        response = _run(prompt)
        save_to_memory(user_question or "Analyze this audio.", response)
        return response
    except Exception as e:
        return f"Error analyzing audio: {e}"


def generate_video_response(caption: str, summary: str,
                            video_info: dict,
                            user_question: str = "") -> str:
    """Response grounded in video frame analysis."""
    try:
        duration = video_info.get("duration_seconds", 0)
        frames   = video_info.get("extracted_frames", 0)

        if user_question:
            prompt = (
                f"The user uploaded a video and asked: '{user_question}'\n"
                f"The video is {duration} seconds long. Key frames show: {caption}\n"
                f"Video overview: {summary}\n"
                f"Answer the user's question about the video.\nReply:"
            )
        else:
            prompt = (
                f"The user uploaded a video ({duration} seconds, {frames} frames analyzed).\n"
                f"The video appears to show: {caption}\n"
                f"Overall summary: {summary}\n"
                f"Describe what happens in the video in a clear, helpful way.\nReply:"
            )
        response = _run(prompt)
        save_to_memory(user_question or "Analyze this video.", response)
        return response
    except Exception as e:
        return f"Error analyzing video: {e}"


def generate_document_response(doc_context: str, doc_name: str,
                                page_count: int,
                                user_question: str) -> str:
    """Response grounded in RAG document retrieval."""
    try:
        if not doc_context:
            return (f"I couldn't find relevant content in {doc_name} "
                    f"for your question. Try rephrasing it.")
        prompt = (
            f"Answer the question based only on the document content below.\n"
            f"Document: {doc_name} ({page_count} pages)\n"
            f"Relevant content: {doc_context[:600]}\n"
            f"Question: {user_question}\n"
            f"Answer:"
        )
        response = _run(prompt)
        save_to_memory(user_question, response)
        return response
    except Exception as e:
        return f"Error querying document: {e}"


def clear_memory():
    global _memory
    _memory = None
    _get_memory()
