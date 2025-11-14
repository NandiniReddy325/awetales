import io
import json
from typing import List, Dict

import requests
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="Speaker Conversation Analyzer", layout="wide")

st.sidebar.title("Settings")
backend_url = st.sidebar.text_input(
    "Backend server address",
    value="http://127.0.0.1:8000",
    help="Usually keep this as is if you are running the backend on this computer.",
)
process_endpoint = f"{backend_url.rstrip('/')}/api/v1/process"
download_endpoint = f"{backend_url.rstrip('/')}/api/v1/download"

st.title("Target Speaker Diarization and ASR System")
st.caption("Upload a conversation and a short sample of the person you care about. The app will find their speech, separate it, and show the conversation by speaker.")

col1, col2 = st.columns(2)
with col1:
    mixture_file = st.file_uploader(
        "Conversation audio (WAV/MP3/FLAC/M4A)",
        type=["wav", "mp3", "flac", "m4a"],
        key="mixture_upl",
    )
with col2:
    target_file = st.file_uploader(
        "Target person's voice sample (3–10s)",
        type=["wav", "mp3", "flac", "m4a"],
        key="target_upl",
    )

asr_model = st.selectbox("Speech-to-text engine", ["whisper", "paraformer", "sensevoice"], index=0)

run_btn = st.button("Analyze Conversation", type="primary", disabled=not (mixture_file and target_file))

status_placeholder = st.empty()
result_placeholder = st.container()


def plot_timeline(segments: List[Dict]):
    if not segments:
        return None
    speakers = sorted(list({s["speaker"] for s in segments}))
    fig = go.Figure()
    colors = {}
    palette = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
        "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    ]
    for i, spk in enumerate(speakers):
        colors[spk] = palette[i % len(palette)]

    for seg in segments:
        fig.add_trace(
            go.Bar(
                x=[seg["end"] - seg["start"]],
                y=[seg["speaker"]],
                base=[seg["start"]],
                orientation="h",
                name=seg["speaker"],
                marker_color=colors[seg["speaker"]],
                hovertemplate=(
                    f"Speaker: {seg['speaker']}<br>"
                    f"Start: {seg['start']}s<br>End: {seg['end']}s<br>"
                    f"Text: {seg.get('text','').strip()}<br>"
                    f"Conf: {seg.get('confidence','')}")
            )
        )

    fig.update_layout(
        barmode="overlay",
        xaxis_title="Time (s)",
        yaxis_title="Speakers",
        showlegend=False,
        height=300 + 20 * len(speakers),
        margin=dict(l=60, r=30, t=30, b=40),
    )
    return fig


if run_btn:
    try:
        status_placeholder.info("Uploading files and starting processing…")
        files = {
            "mixture": (mixture_file.name, mixture_file.getvalue(), mixture_file.type or "application/octet-stream"),
            "target": (target_file.name, target_file.getvalue(), target_file.type or "application/octet-stream"),
        }
        data = {"asr_model": asr_model}
        resp = requests.post(process_endpoint, files=files, data=data, timeout=600)
        if resp.status_code != 200:
            status_placeholder.error(f"API error: {resp.status_code} - {resp.text}")
        else:
            payload = resp.json()
            status_placeholder.success("Processing completed.")
            with result_placeholder:
                left, right = st.columns([2, 1])
                with left:
                    st.subheader("Who is speaking when")
                    diar = payload.get("diarization", [])

                    speakers = sorted(list({s.get("speaker", "Unknown") for s in diar})) if diar else []
                    num_speakers = payload.get("num_speakers", len(speakers))
                    total_duration = payload.get("total_duration")

                    st.markdown(f"**Detected speakers:** {num_speakers}")
                    if speakers:
                        st.markdown("**Speakers:** " + ", ".join(speakers))
                    if total_duration is not None:
                        st.markdown(f"**Total duration:** {round(total_duration, 2)} s")

                    st.json(diar)
                    fig = plot_timeline(diar)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)

                    st.subheader("Conversation transcript")
                    if diar:
                        for seg in diar:
                            speaker = seg.get("speaker", "Unknown")
                            start = seg.get("start", 0)
                            end = seg.get("end", 0)
                            text = (seg.get("text") or "").strip()
                            st.markdown(f"**{speaker} [{start:.2f}–{end:.2f}s]:** {text}")
                    else:
                        st.info("No diarization segments returned.")

                with right:
                    st.subheader("Target person's audio only")
                    target_path = payload.get("target_audio_path")
                    if target_path:
                        # Download target audio via API proxy endpoint
                        try:
                            dl_url = f"{download_endpoint}/target_audio"
                            r = requests.get(dl_url, params={"file_path": target_path}, timeout=120)
                            if r.status_code == 200:
                                st.audio(io.BytesIO(r.content), format="audio/wav")
                            else:
                                st.warning("Could not download audio via API. Check server logs.")
                        except Exception as e:
                            st.warning(f"Audio download failed: {e}")
                    else:
                        st.info("No target audio path returned.")

                st.markdown("---")
    except requests.exceptions.ConnectionError:
        status_placeholder.error("Cannot reach backend. Ensure FastAPI is running and URL is correct.")
    except Exception as e:
        status_placeholder.error(f"Unexpected error: {e}")
else:
    st.info("Select mixture and target audio to enable processing.")
