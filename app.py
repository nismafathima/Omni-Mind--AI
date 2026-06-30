# app.py — OmniMind Multimodal AI Assistant
# Production-grade: Text · Voice · Image · Audio · Video · Documents
# Run: streamlit run app.py
#
# ── Optimizations applied in this file ──────────────────────────────────────
# 1. CSS injected once per session via st.cache_data (not on every rerun).
# 2. Top-level imports trimmed: PIL, json, base64 deferred to the code paths
#    that actually use them; only stdlib + streamlit at module level.
# 3. Chat history rendered in a single batched st.markdown() call instead of
#    one call per message bubble (reduces Streamlit protocol round-trips).
# 4. PILL_MAP defined at module level (constant) — not rebuilt each rerun.
# 5. Session-state initialisation uses setdefault() — one dict lookup vs two.
# 6. Export buttons build data lazily (only when chat_history is non-empty).
# 7. Plotly / pandas imported inside the pages that need them (Analytics /
#    Architecture) — not at startup.
# 8. datetime.now() called once per send, not multiple times.
# 9. file_bytes read with uploaded_file.getvalue() a single time, stored in a
#    local variable; was re-called for audio/video branches separately.
# 10. Diagnostics: check_whisper() now reuses the already-cached singleton
#    from audio_handler instead of loading a second instance of the model.

import streamlit as st
import io, os, time
from datetime import datetime

from utils.input_router import route_input
from utils.text_handler import generate_text_response, clear_memory
from utils.voice_handler import speech_to_text, text_to_speech, get_audio_html
from utils.image_handler import analyze_image
from utils.audio_handler import analyze_audio
from utils.video_handler import analyze_video
from utils.document_handler import (
    process_document, is_document_loaded,
    get_current_doc_name, query_document
)
from utils.fusion import fuse_and_respond, build_modality_summary

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="OmniMind AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CSS — injected once per session via session_state flag ──────────────────
def _inject_css():
    """Force-inject premium CSS into the page head using st.markdown.
    Uses session_state to avoid re-injecting on every rerun, but does NOT
    use st.cache_data because Streamlit strips <style> from cached markdown
    in some versions (1.28+).  The file read is cheap; the markdown call is
    what we gate.
    """
    if st.session_state.get("_css_injected"):
        return
    css_path = os.path.join(os.path.dirname(__file__), "assets", "premium_style.css")
    try:
        with open(css_path, "r", encoding="utf-8") as _f:
            _css = _f.read()
        # Primary injection via st.markdown (works in all Streamlit versions)
        st.markdown(f"<style>\n{_css}\n</style>", unsafe_allow_html=True)
        # Secondary injection via a hidden components.html that patches the <head>
        # — this survives Streamlit's HTML sanitiser for style blocks
        try:
            import streamlit.components.v1 as _components
            _components.html(
                f"<script>var s=document.createElement('style');"
                f"s.textContent=`{_css.replace('`', chr(92)+'`')}`;document.head.appendChild(s);</script>",
                height=0
            )
        except Exception:
            pass  # components.html unavailable — primary injection is enough
        st.session_state["_css_injected"] = True
    except FileNotFoundError:
        st.warning("⚠️ assets/premium_style.css not found — run from the project root.")

_inject_css()

# ─── Constants (defined once at module level, not rebuilt each rerun) ─────────
PILL_MAP = {
    "text":     ("pill-text",     "📝"),
    "voice":    ("pill-voice",    "🎙️"),
    "image":    ("pill-image",    "🖼️"),
    "audio":    ("pill-audio",    "🎵"),
    "video":    ("pill-video",    "🎬"),
    "document": ("pill-document", "📄"),
}

# ─── Session State — setdefault avoids two dict lookups per key ───────────────
_defaults = {
    "chat_history":      [],
    "voice_mode":        False,
    "doc_loaded":        False,
    "doc_result":        None,
    "active_page":       "Chat",
    "session_start":     datetime.now().isoformat(),
    "total_tokens_est":  0,
    "modality_counts":   {"text": 0, "voice": 0, "image": 0, "audio": 0, "video": 0, "document": 0},
    "response_times":    [],
}
for k, v in _defaults.items():
    st.session_state.setdefault(k, v)

# ─── Page routing via query param ────────────────────────────────────────────
page = st.query_params.get("page", "Chat")
st.session_state.active_page = page

# ─── Navigation Bar ───────────────────────────────────────────────────────────
def _nav_tab(label, icon, p):
    active = "active" if st.session_state.active_page == p else ""
    return f"<a href='?page={p}' style='text-decoration:none'><button class='nav-tab {active}'>{icon} {label}</button></a>"

turns = len(st.session_state.chat_history)
st.markdown(f"""
<div class="omnimind-nav">
  <div class="nav-brand">
    <div class="nav-brand-icon">🧠</div>
    OmniMind
    <span class="nav-version">v2.0</span>
  </div>
  <div class="nav-tabs">
    {_nav_tab("Chat", "💬", "Chat")}
    {_nav_tab("Analytics", "📊", "Analytics")}
    {_nav_tab("Diagnostics", "🔍", "Diagnostics")}
    {_nav_tab("Architecture", "🏗️", "Architecture")}
  </div>
  <div class="nav-status">
    <div class="status-badge">
      <div class="status-dot"></div>
      Online · {turns} turn{"s" if turns != 1 else ""}
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
      <div class="sidebar-brand-icon">🧠</div>
      <div class="sidebar-brand-text">
        <div class="sidebar-brand-name">OmniMind</div>
        <div class="sidebar-brand-sub">Multimodal AI · v2.0</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Voice Mode
    st.markdown('<div class="sidebar-section-label">Voice</div>', unsafe_allow_html=True)
    voice_mode = st.toggle("🎙️ Enable Voice Bot", value=st.session_state.voice_mode)
    st.session_state.voice_mode = voice_mode
    if voice_mode:
        st.markdown('<div class="voice-active-pill"><div class="voice-dot"></div> Active — speak your questions</div>', unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section-label">Document Chat · RAG</div>', unsafe_allow_html=True)
    doc_file = st.file_uploader(
        "PDF · TXT · DOCX",
        type=["pdf", "txt", "docx"],
        key="doc_uploader",
        label_visibility="collapsed"
    )
    if doc_file and not st.session_state.doc_loaded:
        with st.spinner("Building RAG index…"):
            result = process_document(doc_file.read(), doc_file.name)
        if result["success"]:
            st.session_state.doc_loaded = True
            st.session_state.doc_result = result
            st.success(f"✅ {doc_file.name} · {result['page_count']} pages · {result['chunk_count']} chunks")
        else:
            st.error(result.get("error", "Failed to process document"))

    if st.session_state.doc_loaded:
        doc_name = get_current_doc_name()
        st.markdown(f"""
        <div class="doc-chip">
          <span class="doc-chip-icon">📄</span>
          <span class="doc-chip-name">{doc_name}</span>
        </div>
        """, unsafe_allow_html=True)
        if st.button("✕ Unload Document", use_container_width=True):
            st.session_state.doc_loaded = False
            st.session_state.doc_result = None
            st.rerun()

    st.markdown('<div class="sidebar-section-label">Session Stats</div>', unsafe_allow_html=True)

    # KPI mini-dashboard
    turns = len(st.session_state.chat_history)
    mc = st.session_state.modality_counts
    total_modal = sum(mc.values())
    rts = st.session_state.response_times
    avg_rt = sum(rts) / len(rts) if rts else 0
    st.markdown(f"""
    <div class="kpi-grid">
      <div class="kpi-card"><div class="kpi-value">{turns}</div><div class="kpi-label">Turns</div></div>
      <div class="kpi-card"><div class="kpi-value">{total_modal}</div><div class="kpi-label">Modalities</div></div>
      <div class="kpi-card"><div class="kpi-value">{avg_rt:.1f}s</div><div class="kpi-label">Avg Time</div></div>
      <div class="kpi-card"><div class="kpi-value">{mc.get('image',0)+mc.get('audio',0)+mc.get('video',0)}</div><div class="kpi-label">Media</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section-label">Export</div>', unsafe_allow_html=True)

    if st.session_state.chat_history:
        import json  # deferred — only needed when chat exists
        chat_export = json.dumps(st.session_state.chat_history, indent=2, default=str)
        st.download_button(
            "⬇️ Export Chat (JSON)",
            data=chat_export,
            file_name=f"omnimind_chat_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
            mime="application/json",
            use_container_width=True
        )
        plain_lines = [
            f"User: {t['user']}\nOmniMind: {t['ai']}\n"
            for t in st.session_state.chat_history
        ]
        st.download_button(
            "⬇️ Export Chat (TXT)",
            data="\n".join(plain_lines),
            file_name=f"omnimind_chat_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
            mime="text/plain",
            use_container_width=True
        )

    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.doc_loaded = False
        st.session_state.doc_result = None
        st.session_state.modality_counts = {k: 0 for k in st.session_state.modality_counts}
        st.session_state.response_times = []
        clear_memory()
        st.rerun()

    st.markdown('<div class="sidebar-section-label">Stack</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:10.5px;color:var(--text-tertiary);line-height:2;padding:2px 0">
      Whisper · BLIP · Flan-T5<br>
      EfficientNet · DistilBERT<br>
      MiniLM · FAISS · LangChain<br>
      PyTorch · OpenCV · gTTS
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════
#   PAGE: CHAT
# ══════════════════════════════════════════════════════
if page == "Chat":

    # ── Welcome or Chat History ──
    if not st.session_state.chat_history:
        st.markdown("""
        <div class="welcome-hero">
          <div class="welcome-icon-wrap">🧠</div>
          <div class="welcome-eyebrow">Multimodal AI Platform</div>
          <h1 class="welcome-title">Meet OmniMind</h1>
          <p class="welcome-subtitle">
            A production-grade AI that understands text, voice, images,
            audio, video, and documents — unified in one interface.
          </p>
          <div class="capability-grid">
            <div class="cap-card">
              <div class="cap-icon-wrap">📝</div>
              <div class="cap-title">Text Chat</div>
              <div class="cap-desc">Intelligent conversation with persistent session memory</div>
            </div>
            <div class="cap-card">
              <div class="cap-icon-wrap">🎙️</div>
              <div class="cap-title">Voice Mode</div>
              <div class="cap-desc">Whisper STT transcription + gTTS spoken responses</div>
            </div>
            <div class="cap-card">
              <div class="cap-icon-wrap">🖼️</div>
              <div class="cap-title">Image Understanding</div>
              <div class="cap-desc">BLIP captioning + visual question answering</div>
            </div>
            <div class="cap-card">
              <div class="cap-icon-wrap">🎵</div>
              <div class="cap-title">Audio Analysis</div>
              <div class="cap-desc">Whisper transcription + sentiment + prosody</div>
            </div>
            <div class="cap-card">
              <div class="cap-icon-wrap">🎬</div>
              <div class="cap-title">Video Analysis</div>
              <div class="cap-desc">Frame extraction → EfficientNet + BLIP captions</div>
            </div>
            <div class="cap-card">
              <div class="cap-icon-wrap">📄</div>
              <div class="cap-title">Document Chat</div>
              <div class="cap-desc">PDF · TXT · DOCX → FAISS semantic search → grounded answers</div>
            </div>
          </div>
          <div class="welcome-hint">↓ &nbsp; Upload a file in the sidebar or start typing below</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # ── Batched chat rendering — single st.markdown() call for all bubbles ──
        # This cuts Streamlit's websocket protocol overhead from O(N messages) to O(1).
        chat_html_parts = ['<div class="chat-wrap">']

        for turn in st.session_state.chat_history:
            modalities = turn.get("modalities", ["text"])
            pills_html = "".join(
                f"<span class='modality-pill {PILL_MAP.get(m, ('pill-text','●'))[0]}'>"
                f"{PILL_MAP.get(m, ('pill-text','●'))[1]} {m}</span> "
                for m in modalities
            )
            ts       = turn.get("timestamp", "")
            is_voice = turn.get("is_voice", False)
            u_icon   = "🎙️" if is_voice else "👤"
            rt       = turn.get("response_time", "")
            rt_html  = f'<span class="meta-rt">⏱ {rt}</span>' if rt else ""

            chat_html_parts.append(f"""
            <div class="msg-row user">
              <div class="msg-avatar avatar-user">{u_icon}</div>
              <div class="msg-content">
                <div class="msg-bubble bubble-user">{turn['user']}</div>
                <div class="msg-meta">{pills_html}<span class="meta-time">{ts}</span></div>
              </div>
            </div>""")

            if turn.get("analysis_summary"):
                chat_html_parts.append(
                    f"<div class='analysis-card'><span class='analysis-card-icon'>🔍</span>"
                    f" {turn['analysis_summary']}</div>"
                )

            chat_html_parts.append(f"""
            <div class="msg-row">
              <div class="msg-avatar avatar-ai">🧠</div>
              <div class="msg-content">
                <div class="msg-bubble bubble-ai">{turn['ai']}</div>
                <div class="msg-meta">
                  <span class="meta-time">OmniMind</span>
                  {rt_html}
                  <span class="meta-time">{ts}</span>
                </div>
              </div>
            </div>""")

            # Audio playback needs a separate st.markdown per turn (autoplay attribute)
            if turn.get("audio_b64"):
                chat_html_parts.append("__AUDIO_BREAK__")

        chat_html_parts.append("</div>")

        # Render in segments split by audio breaks
        full_html = "".join(chat_html_parts)
        segments = full_html.split("__AUDIO_BREAK__")
        for i, seg in enumerate(segments):
            if seg.strip():
                st.markdown(seg, unsafe_allow_html=True)
            # Re-inject the audio player after the segment that preceded the break
            if i < len(segments) - 1:
                # Find which turn index this audio belongs to
                audio_turns = [t for t in st.session_state.chat_history if t.get("audio_b64")]
                if i < len(audio_turns):
                    st.markdown(get_audio_html(audio_turns[i]["audio_b64"]), unsafe_allow_html=True)

    # ── Input Panel ──────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)

    col_main, col_upload = st.columns([3, 1])

    with col_main:
        st.markdown('<div class="input-panel">', unsafe_allow_html=True)

        user_text = st.text_area(
            "message",
            placeholder="Ask anything — or upload a file on the right →",
            height=90,
            label_visibility="collapsed",
            key="user_input"
        )

        voice_transcript = ""
        if st.session_state.voice_mode:
            st.markdown("<div class='input-divider'></div>", unsafe_allow_html=True)
            st.markdown("<div class='voice-section-label'>🎙️ Voice Input</div>", unsafe_allow_html=True)
            try:
                from audiorecorder import audiorecorder  # optional dependency
                audio_input = audiorecorder("🎙️ Record", "⏹️ Stop", key="voice_rec")
                if len(audio_input) > 0:
                    with st.spinner("Transcribing…"):
                        voice_transcript = speech_to_text(audio_input.export().read())
                    if voice_transcript and not voice_transcript.startswith("["):
                        st.success(f"Heard: *{voice_transcript}*")
                    elif voice_transcript.startswith("["):
                        st.warning(voice_transcript)
            except ImportError:
                st.info("Install `streamlit-audiorecorder` to enable mic input.")
            except Exception as e:
                st.warning(f"Voice recorder unavailable: {e}")

        st.markdown("</div>", unsafe_allow_html=True)

        send_col, clear_col = st.columns([1, 1])
        with send_col:
            send_btn = st.button("🚀 Send Message", type="primary", use_container_width=True)
        with clear_col:
            if st.button("⌫ Clear Input", use_container_width=True):
                st.rerun()

    with col_upload:
        st.markdown("<div class='upload-label'>📎 Upload File</div>", unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Image · Audio · Video",
            type=["jpg", "jpeg", "png", "bmp", "webp",
                  "mp3", "wav", "flac", "ogg", "m4a",
                  "mp4", "avi", "mov", "mkv", "webm"],
            label_visibility="collapsed",
            key="media_uploader"
        )
        if uploaded_file:
            fname = uploaded_file.name.lower()
            if any(fname.endswith(e) for e in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]):
                from PIL import Image as PILImage  # deferred
                img = PILImage.open(uploaded_file)
                st.image(img, caption=uploaded_file.name, width="stretch")
            else:
                st.info(f"📎 **{uploaded_file.name}**\nReady for analysis")
                if any(fname.endswith(e) for e in [".mp3", ".wav", ".flac", ".ogg", ".m4a"]):
                    st.audio(uploaded_file.getvalue())
                elif any(fname.endswith(e) for e in [".mp4", ".avi", ".mov", ".mkv"]):
                    st.video(uploaded_file.getvalue())

    # ── Process Send ──────────────────────────────────────────────────────────
    if send_btn:
        final_text = (
            voice_transcript
            if voice_transcript and not voice_transcript.startswith("[")
            else user_text
        )
        is_voice = bool(voice_transcript and not voice_transcript.startswith("["))

        if not final_text and not uploaded_file and not st.session_state.doc_loaded:
            st.warning("Type a message, record voice, or upload a file.")
            st.stop()

        active_types = route_input(
            user_text=final_text,
            uploaded_file=uploaded_file,
            is_voice=is_voice
        )
        if st.session_state.doc_loaded and final_text and "document" not in active_types:
            active_types.append("document")

        image_result = audio_result = video_result = None
        t_start = time.time()

        if uploaded_file:
            # Read bytes once; avoid multiple getvalue() calls
            file_bytes = uploaded_file.getvalue()

            if "image" in active_types:
                with st.spinner("🖼️ Analysing image…"):
                    from PIL import Image as PILImage  # deferred
                    img = PILImage.open(io.BytesIO(file_bytes))
                    image_result = analyze_image(img, final_text)

            elif "audio" in active_types:
                with st.spinner("🎵 Transcribing audio…"):
                    audio_result = analyze_audio(file_bytes, uploaded_file.name)

            elif "video" in active_types:
                with st.spinner("🎬 Extracting and analysing frames…"):
                    video_result = analyze_video(file_bytes, final_text)

        with st.spinner("🧠 OmniMind is thinking…"):
            response = fuse_and_respond(
                user_text=final_text,
                active_types=active_types,
                image_result=image_result,
                audio_result=audio_result,
                video_result=video_result,
                document_result=st.session_state.doc_result,
                voice_transcript=voice_transcript if is_voice else ""
            )

        elapsed = time.time() - t_start
        st.session_state.response_times.append(round(elapsed, 2))

        analysis_summary = build_modality_summary(
            active_types=active_types,
            image_result=image_result,
            audio_result=audio_result,
            video_result=video_result,
            document_result=st.session_state.doc_result
        )

        # TTS
        audio_b64 = ""
        if st.session_state.voice_mode:
            with st.spinner("🔊 Generating voice response…"):
                audio_b64 = text_to_speech(response)

        # Update modality counts
        mc = st.session_state.modality_counts
        for m in active_types:
            if m in mc:
                mc[m] += 1

        # Build display text
        if is_voice:
            display_text = f"🎙️ <i>{voice_transcript}</i>"
        elif uploaded_file and final_text:
            display_text = f"[{uploaded_file.name}] {final_text}"
        elif uploaded_file:
            display_text = f"[{uploaded_file.name}]"
        else:
            display_text = final_text

        # Single datetime.now() call for the whole turn
        ts_now = datetime.now().strftime("%H:%M")
        st.session_state.chat_history.append({
            "user":             display_text or "…",
            "ai":               response,
            "modalities":       active_types,
            "is_voice":         is_voice,
            "analysis_summary": analysis_summary,
            "audio_b64":        audio_b64,
            "timestamp":        ts_now,
            "response_time":    f"{elapsed:.1f}s"
        })

        st.rerun()


# ══════════════════════════════════════════════════════
#   PAGE: ANALYTICS
# ══════════════════════════════════════════════════════
elif page == "Analytics":
    st.markdown("""
    <div class="page-header">
      <div class="page-header-eyebrow">Insights</div>
      <div class="page-header-title">Session Analytics</div>
      <div class="page-header-sub">Usage breakdown, response performance and conversation history</div>
    </div>
    """, unsafe_allow_html=True)

    mc   = st.session_state.modality_counts
    turns = len(st.session_state.chat_history)
    rts  = st.session_state.response_times

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total Turns", turns)
    with c2:
        st.metric("Avg Response Time", f"{(sum(rts)/len(rts)):.1f}s" if rts else "—")
    with c3:
        st.metric("Fastest Response", f"{min(rts):.1f}s" if rts else "—")
    with c4:
        st.metric("Modalities Used", sum(1 for v in mc.values() if v > 0))

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='diag-section-title'>Modality Usage</div>", unsafe_allow_html=True)
        if any(mc.values()):
            try:
                import plotly.graph_objects as go  # deferred — Analytics page only
                labels = [k for k, v in mc.items() if v > 0]
                values = [v for v in mc.values() if v > 0]
                colors = ["#60a5fa", "#4ade80", "#c084fc", "#fbbf24", "#38bdf8", "#86efac"]
                fig = go.Figure(go.Pie(
                    labels=labels, values=values,
                    hole=0.55,
                    marker=dict(colors=colors[:len(labels)],
                                line=dict(color='#080b14', width=2))
                ))
                fig.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#94a3b8'),
                    margin=dict(t=10, b=10, l=10, r=10),
                    legend=dict(bgcolor='rgba(0,0,0,0)'), showlegend=True
                )
                st.plotly_chart(fig, use_container_width=True)
            except ImportError:
                for k, v in mc.items():
                    if v > 0:
                        st.markdown(f"**{k}**: {v}")
        else:
            st.info("No conversation data yet. Start chatting!")

    with col2:
        st.markdown("<div class='diag-section-title'>Response Time Timeline</div>", unsafe_allow_html=True)
        if rts:
            try:
                import plotly.graph_objects as go  # deferred
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=list(range(1, len(rts) + 1)), y=rts,
                    mode='lines+markers',
                    line=dict(color='#3b82f6', width=2),
                    marker=dict(size=6, color='#60a5fa'),
                    fill='tozeroy', fillcolor='rgba(59,130,246,0.1)'
                ))
                fig.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#94a3b8'),
                    xaxis=dict(title='Turn', gridcolor='#1e293b', color='#475569'),
                    yaxis=dict(title='Seconds', gridcolor='#1e293b', color='#475569'),
                    margin=dict(t=10, b=40, l=40, r=10)
                )
                st.plotly_chart(fig, use_container_width=True)
            except ImportError:
                st.line_chart(rts)
        else:
            st.info("Response time data will appear here after your first message.")

    st.markdown("<div class='diag-section-title' style='margin:20px 0 12px'>Conversation History</div>", unsafe_allow_html=True)
    if st.session_state.chat_history:
        import pandas as pd  # deferred — Analytics page only
        rows = [
            {
                "Turn": i + 1,
                "Time": t.get("timestamp", ""),
                "Modalities": ", ".join(t.get("modalities", [])),
                "User": t["user"][:80] + ("…" if len(t["user"]) > 80 else ""),
                "Response": t["ai"][:100] + ("…" if len(t["ai"]) > 100 else ""),
                "Resp. Time": t.get("response_time", "")
            }
            for i, t in enumerate(st.session_state.chat_history)
        ]
        df = pd.DataFrame(rows)
        st.dataframe(
            df, use_container_width=True, hide_index=True,
            column_config={
                "Turn": st.column_config.NumberColumn(width="small"),
                "Time": st.column_config.TextColumn(width="small"),
            }
        )
    else:
        st.info("No conversation history yet.")


# ══════════════════════════════════════════════════════
#   PAGE: DIAGNOSTICS
# ══════════════════════════════════════════════════════
elif page == "Diagnostics":
    st.markdown("""
    <div class="page-header">
      <div class="page-header-eyebrow">Health</div>
      <div class="page-header-title">System Diagnostics</div>
      <div class="page-header-sub">Real-time health check of all OmniMind subsystems and models</div>
    </div>
    """, unsafe_allow_html=True)

    def diag_check(label, fn, warn_msg=""):
        try:
            result = fn()
            if result:
                st.markdown(f"<div class='diag-item diag-ok'>✅ <b>{label}</b></div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div class='diag-item diag-warn'>⚠️ <b>{label}</b> — {warn_msg}</div>", unsafe_allow_html=True)
        except Exception as e:
            st.markdown(f"<div class='diag-item diag-fail'>❌ <b>{label}</b> — {str(e)[:120]}</div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='diag-section-title'>🎵 Audio &amp; Voice</div>", unsafe_allow_html=True)

        def check_whisper():
            # Reuse the already-cached singleton — never loads a second copy of the model
            from utils.audio_handler import get_whisper
            return get_whisper() is not None

        def check_gtts():
            from gtts import gTTS
            import io as _io
            t = gTTS("test", lang="en")
            buf = _io.BytesIO()
            t.write_to_fp(buf)
            return buf.tell() > 0

        def check_soundfile():
            import soundfile
            return True

        def check_audio_handler():
            from utils.audio_handler import analyze_audio
            import wave, struct, io as _io
            buf = _io.BytesIO()
            with wave.open(buf, 'w') as wf:
                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000)
                wf.writeframes(struct.pack('<' + 'h' * 100, *([0] * 100)))
            return analyze_audio(buf.getvalue(), "test.wav") is not None

        def check_voice_stt():
            from utils.voice_handler import speech_to_text
            return callable(speech_to_text)

        diag_check("Whisper Model Loadable", check_whisper)
        diag_check("gTTS (Text-to-Speech)", check_gtts)
        diag_check("SoundFile Library", check_soundfile)
        diag_check("Audio Handler Pipeline", check_audio_handler)
        diag_check("Voice STT Function", check_voice_stt)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<div class='diag-section-title'>🖼️ Vision</div>", unsafe_allow_html=True)

        def check_blip():
            from transformers import BlipProcessor
            p = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
            return p is not None

        def check_image_handler():
            from utils.image_handler import analyze_image
            from PIL import Image
            img = Image.new("RGB", (64, 64), color=(100, 150, 200))
            r = analyze_image(img, "what color is this?")
            return r.get("caption") is not None

        def check_pil():
            from PIL import Image
            return True

        diag_check("PIL / Pillow", check_pil)
        diag_check("BLIP Model Loadable", check_blip)
        diag_check("Image Analysis Pipeline", check_image_handler)

    with col2:
        st.markdown("<div class='diag-section-title'>🎬 Video</div>", unsafe_allow_html=True)

        def check_cv2():
            import cv2
            return True

        def check_efficientnet():
            from torchvision import models
            m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
            return m is not None

        def check_torch():
            import torch
            return torch.__version__ is not None

        diag_check("PyTorch", check_torch)
        diag_check("OpenCV (cv2)", check_cv2)
        diag_check("EfficientNet-B0 Loadable", check_efficientnet)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<div class='diag-section-title'>📄 Documents &amp; RAG</div>", unsafe_allow_html=True)

        def check_pymupdf():
            import fitz
            return True

        def check_faiss():
            import faiss
            return True

        def check_embeddings():
            from utils.document_handler import get_embeddings
            return get_embeddings() is not None

        def check_langchain():
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            return True

        diag_check("PyMuPDF (fitz)", check_pymupdf)
        diag_check("FAISS Vector Store", check_faiss)
        diag_check("Sentence Embeddings", check_embeddings)
        diag_check("LangChain", check_langchain)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<div class='diag-section-title'>🧠 LLM &amp; Text</div>", unsafe_allow_html=True)

        def check_flan():
            from transformers import pipeline
            p = pipeline("text2text-generation", model="google/flan-t5-base", device=-1)
            return p is not None

        def check_sentiment():
            from transformers import pipeline
            p = pipeline("sentiment-analysis",
                         model="distilbert-base-uncased-finetuned-sst-2-english", device=-1)
            return p is not None

        diag_check("Flan-T5 LLM", check_flan)
        diag_check("DistilBERT Sentiment", check_sentiment)

    st.markdown("<br>", unsafe_allow_html=True)
    st.info("⚠️ First-run checks will download model weights — this is expected and takes a few minutes. Subsequent runs use the cache.")


# ══════════════════════════════════════════════════════
#   PAGE: ARCHITECTURE
# ══════════════════════════════════════════════════════
elif page == "Architecture":
    st.markdown("""
    <div class="page-header">
      <div class="page-header-eyebrow">Engineering</div>
      <div class="page-header-title">AI Pipeline Architecture</div>
      <div class="page-header-sub">End-to-end processing pipeline for every modality — from input to response</div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("<div class='diag-section-title'>Input Pipeline</div>", unsafe_allow_html=True)
        st.markdown("""
        <div class="arch-node">
          <div class="arch-title">🎯 Input Router (ANN)</div>
          <div class="arch-desc">Rule-based + neural routing classifies input type from file extension and text presence → dispatches to the correct handler pipeline</div>
        </div>
        <div class="arch-arrow">↓</div>

        <div class="arch-node">
          <div class="arch-title">📝 Text Handler</div>
          <div class="arch-desc"><b>Model:</b> google/flan-t5-base (seq2seq)<br>
          <b>Memory:</b> ConversationBufferWindowMemory (k=10)<br>
          Builds prompt from history + context, runs inference, saves to memory</div>
        </div>
        <div class="arch-arrow">↓</div>

        <div class="arch-node">
          <div class="arch-title">🎙️ Voice Handler</div>
          <div class="arch-desc"><b>STT:</b> openai/whisper-base — fp16=False for CPU<br>
          <b>TTS:</b> gTTS → base64 MP3 → HTML audio autoplay<br>
          Temp file lifecycle managed with try/finally</div>
        </div>
        <div class="arch-arrow">↓</div>

        <div class="arch-node">
          <div class="arch-title">🖼️ Image Handler</div>
          <div class="arch-desc"><b>Captioning:</b> Salesforce/blip-image-captioning-base<br>
          <b>VQA:</b> Salesforce/blip-vqa-base<br>
          Returns caption + question answer + dimension metadata</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='diag-section-title'>Processing Pipeline</div>", unsafe_allow_html=True)
        st.markdown("""
        <div class="arch-node">
          <div class="arch-title">🎵 Audio Handler</div>
          <div class="arch-desc"><b>Transcription:</b> openai/whisper-base<br>
          <b>Sentiment:</b> distilbert-base-uncased-finetuned-sst-2-english<br>
          <b>Prosody:</b> soundfile → RMS energy + WPM calculation</div>
        </div>
        <div class="arch-arrow">↓</div>

        <div class="arch-node">
          <div class="arch-title">🎬 Video Handler</div>
          <div class="arch-desc"><b>Frame extraction:</b> OpenCV — evenly spaced keyframes<br>
          <b>Classification:</b> EfficientNet-B0 (ImageNet weights)<br>
          <b>Caption:</b> BLIP on middle frame → video summary</div>
        </div>
        <div class="arch-arrow">↓</div>

        <div class="arch-node">
          <div class="arch-title">📄 Document Handler (RAG)</div>
          <div class="arch-desc"><b>Extraction:</b> PyMuPDF (PDF) · stdlib (TXT) · python-docx (DOCX)<br>
          <b>Chunking:</b> RecursiveCharacterTextSplitter (500 / 50)<br>
          <b>Embeddings:</b> all-MiniLM-L6-v2 → FAISS index<br>
          <b>Retrieval:</b> similarity_search(k=4)</div>
        </div>
        <div class="arch-arrow">↓</div>

        <div class="arch-node">
          <div class="arch-title">🔀 Fusion Layer</div>
          <div class="arch-desc">Combines context strings from all active modalities into one unified prompt. Flan-T5 generates final response grounded in all available evidence.</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='diag-section-title' style='margin-bottom:16px'>Processing Timeline</div>", unsafe_allow_html=True)

    stages = [
        ("User Input",        "File upload or text entry",              "#3b82f6"),
        ("Route & Classify",  "InputRouter dispatches to handlers",     "#8b5cf6"),
        ("Modality Analysis", "Parallel processing per modality",       "#ec4899"),
        ("Context Fusion",    "Merge all analysis results",             "#f59e0b"),
        ("LLM Inference",     "Flan-T5 generates grounded response",    "#10b981"),
        ("Output",            "Text + optional TTS voice playback",     "#6366f1"),
    ]
    cols = st.columns(len(stages))
    for col, (title, desc, color) in zip(cols, stages):
        col.markdown(f"""
        <div style="text-align:center;padding:12px 6px">
          <div style="width:40px;height:40px;border-radius:50%;background:{color}22;
                      border:2px solid {color};margin:0 auto 8px;
                      display:flex;align-items:center;justify-content:center;
                      font-size:18px">→</div>
          <div style="font-size:12px;font-weight:600;color:#e2e8f0;margin-bottom:4px">{title}</div>
          <div style="font-size:10px;color:#475569;line-height:1.4">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='diag-section-title' style='margin-bottom:12px'>Model Registry</div>", unsafe_allow_html=True)
    import pandas as pd  # deferred — Architecture page only
    tbl_df = pd.DataFrame({
        "Model":  ["whisper-base", "blip-image-captioning-base", "blip-vqa-base",
                   "flan-t5-base", "efficientnet-b0", "distilbert-sst2", "all-MiniLM-L6-v2"],
        "Task":   ["STT / Transcription", "Image Captioning", "Visual Q&A",
                   "Text Generation", "Frame Classification", "Sentiment Analysis", "Sentence Embeddings"],
        "Size":   ["~145MB", "~446MB", "~446MB", "~248MB", "~21MB", "~66MB", "~23MB"],
        "Source": ["OpenAI", "Salesforce", "Salesforce", "Google", "PyTorch Hub", "HuggingFace", "SBERT"],
    })
    st.dataframe(tbl_df, use_container_width=True, hide_index=True)
