# utils/image_handler.py
# Optimized:
#   - torch.inference_mode() replaces torch.no_grad() for a small extra speedup.
#   - Image is converted to RGB once in analyze_image; sub-functions receive
#     an already-converted image so they don't re-convert.
#   - VQA pipeline is only loaded when a non-empty question is present
#     (no question → no VQA → no 446 MB weight load).
#   - Model device is set to CPU explicitly for reproducibility.
#   - PIL import deferred to avoid paying the cost when the module is imported
#     but image analysis is never requested.

import torch

_blip_processor = None
_blip_model     = None
_vqa_pipe       = None


def get_blip():
    global _blip_processor, _blip_model
    if _blip_processor is None:
        from transformers import BlipProcessor, BlipForConditionalGeneration
        _blip_processor = BlipProcessor.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )
        _blip_model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )
        _blip_model.eval()
    return _blip_processor, _blip_model


def get_vqa():
    global _vqa_pipe
    if _vqa_pipe is None:
        from transformers import pipeline
        _vqa_pipe = pipeline(
            "visual-question-answering",
            model="Salesforce/blip-vqa-base",
            device=-1
        )
    return _vqa_pipe


def caption_image(image) -> str:
    """image must already be RGB PIL.Image."""
    try:
        processor, model = get_blip()
        inputs = processor(image, return_tensors="pt")
        with torch.inference_mode():          # faster than no_grad()
            output = model.generate(**inputs, max_new_tokens=60)
        return processor.decode(output[0], skip_special_tokens=True)
    except Exception as e:
        return f"Caption unavailable: {e}"


def answer_image_question(image, question: str) -> str:
    """image must already be RGB PIL.Image."""
    if not question or not question.strip():
        return ""
    try:
        result = get_vqa()(image, question, top_k=1)
        return result[0]["answer"] if result else "Could not find answer."
    except Exception as e:
        return f"VQA error: {e}"


def analyze_image(image, user_question: str = "") -> dict:
    from PIL import Image as PILImage  # deferred; only needed here
    rgb = image.convert("RGB")
    w, h = rgb.size

    caption = caption_image(rgb)

    # Only load VQA model when there is an actual question
    answer = ""
    if user_question and user_question.strip():
        answer = answer_image_question(rgb, user_question)

    context = (
        f"Image description: {caption}. Size: {w}x{h} pixels. "
        f"{f'Answer to question: {answer}.' if answer else ''}"
    )
    return {
        "caption":         caption,
        "vqa_answer":      answer,
        "width":           w,
        "height":          h,
        "context_for_llm": context,
        "success":         True
    }
