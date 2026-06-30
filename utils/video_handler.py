# utils/video_handler.py
# Optimized:
#   - torch.inference_mode() instead of no_grad() for extra speed.
#   - TRANSFORM defined once at module level (unchanged) — already good.
#   - EfficientNet singleton unchanged — already cached.
#   - torch / torchvision imports kept at top level because they are always
#     needed when this module is used; numpy deferred inside functions.
#   - cap.release() moved into a try/finally to guarantee cleanup.
#   - caption_image call guarded: only imports image_handler when frames exist.

import tempfile, os
from PIL import Image
import torch
import torchvision.transforms as transforms
from torchvision import models

_cnn_model = None

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def get_cnn():
    global _cnn_model
    if _cnn_model is None:
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        model.eval()
        _cnn_model = model
    return _cnn_model


def extract_frames(video_bytes: bytes, num_frames: int = 6):
    """Returns (list[PIL.Image], dict) always — never raises."""
    import numpy as np  # deferred — only needed here
    tmp_path = None
    cap = None
    try:
        import cv2
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
        duration     = total_frames / fps if fps > 0 else 0

        frames = []
        if total_frames > 0:
            indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ret, frame = cap.read()
                if ret:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(Image.fromarray(rgb))

        info = {
            "duration_seconds": round(duration, 1),
            "fps":              round(fps, 1),
            "total_frames":     total_frames,
            "extracted_frames": len(frames)
        }
        return frames, info

    except Exception as e:
        return [], {"duration_seconds": 0, "fps": 0, "total_frames": 0,
                    "extracted_frames": 0, "error": str(e)}
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                pass


def analyze_frame(frame: Image.Image) -> dict:
    try:
        model  = get_cnn()
        tensor = TRANSFORM(frame.convert("RGB")).unsqueeze(0)
        with torch.inference_mode():       # faster than no_grad()
            logits = model(tensor)
            probs  = torch.softmax(logits, dim=1).squeeze()
        top_prob, top_idx = probs.topk(3)
        return {
            "top_class_idx":   int(top_idx[0]),
            "top_confidence":  float(top_prob[0]),
        }
    except Exception:
        return {"top_class_idx": 0, "top_confidence": 0.0}


def analyze_video(video_bytes: bytes, user_question: str = "") -> dict:
    import numpy as np  # deferred
    frames, video_info = extract_frames(video_bytes, num_frames=6)

    if not frames:
        return {
            "summary":         "No frames could be extracted from this video.",
            "video_info":      video_info,
            "context_for_llm": "Video analysis failed — no frames extracted.",
            "success":         False
        }

    # Analyse frames
    frame_results = [
        {"frame_number": i + 1, "confidence": analyze_frame(f)["top_confidence"]}
        for i, f in enumerate(frames)
    ]

    # Caption middle frame (lazy import — only if frames are available)
    caption = "video content"
    try:
        from utils.image_handler import caption_image
        caption = caption_image(frames[len(frames) // 2].convert("RGB"))
    except Exception:
        pass

    avg_conf = np.mean([r["confidence"] for r in frame_results]) if frame_results else 0

    summary = (
        f"Video duration: {video_info.get('duration_seconds', '?')} seconds. "
        f"Analyzed {len(frames)} key frames. "
        f"Visual content: {caption}. "
        f"Average frame analysis confidence: {avg_conf:.1%}."
    )
    context = (
        f"Video analysis: {summary} "
        f"FPS: {video_info.get('fps', '?')}. "
        f"{f'User question: {user_question}' if user_question else ''}"
    )

    return {
        "summary":         summary,
        "caption":         caption,
        "video_info":      video_info,
        "frame_count":     len(frames),
        "frames":          frames,
        "context_for_llm": context,
        "success":         True
    }
