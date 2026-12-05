"""City Object Detection Dashboard — upload a video or image file.

Run:  .venv/bin/streamlit run app.py
"""
from __future__ import annotations

import hashlib
import sys
import tempfile
import time
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="City Object Detection", page_icon="🏙️", layout="wide")

# On a fresh server process, importing torch/ultralytics/OpenCV takes several seconds.
# Paint a loading skeleton first so the page isn't blank, then remove it once imports finish.
_first_load = "detector" not in sys.modules
if _first_load:
    _SKELETON_CSS = """
    <style>
      @keyframes sk-shimmer { 0% { background-position: -400px 0; } 100% { background-position: 400px 0; } }
      .sk { border-radius: 0.65rem; margin-bottom: 0.8rem;
            background: linear-gradient(90deg, rgba(128,128,128,.10) 25%, rgba(128,128,128,.22) 50%,
                                               rgba(128,128,128,.10) 75%);
            background-size: 800px 100%; animation: sk-shimmer 1.4s linear infinite; }
      .sk-row { display: flex; gap: 1rem; }
      .sk-row > .sk { flex: 1; }
      .sk-note { opacity: .6; font-size: .9rem; margin-top: .4rem; }
    </style>"""
    _main_skeleton = st.empty()
    _main_skeleton.html(_SKELETON_CSS + """
      <div class="sk" style="width:55%;height:2.6rem"></div>
      <div class="sk" style="width:40%;height:1.1rem;margin-bottom:1.6rem"></div>
      <div class="sk" style="height:5.5rem"></div>
      <div class="sk-row"><div class="sk" style="height:9rem"></div><div class="sk" style="height:9rem"></div>
        <div class="sk" style="height:9rem"></div></div>
      <div class="sk-note">Loading detection engine…</div>""")
    _side_skeleton = st.sidebar.empty()
    _side_skeleton.html(_SKELETON_CSS + "".join(
        f'<div class="sk" style="width:{w}%;height:{h}rem"></div>'
        for w, h in [(60, 1.6), (35, 1), (100, 2.4), (100, 2.4), (100, 1.6), (100, 2.4), (35, 1), (100, 1.6)]
    ))

import cv2
import numpy as np
import pandas as pd
import plotly.express as px

from detector import CITY_CLASSES, CLASS_COLORS_BGR, QUALITY_MODES, best_device, process_image, process_video

if _first_load:
    _main_skeleton.empty()
    _side_skeleton.empty()

COLOR_MAP = {name: "#{:02x}{:02x}{:02x}".format(b[2], b[1], b[0]) for name, b in CLASS_COLORS_BGR.items()}
CLASS_ICONS = {
    "person": ":material/directions_walk:",
    "bicycle": ":material/pedal_bike:",
    "car": ":material/directions_car:",
    "motorcycle": ":material/two_wheeler:",
    "bus": ":material/directions_bus:",
    "truck": ":material/local_shipping:",
    "traffic light": ":material/traffic:",
    "stop sign": ":material/do_not_disturb_on:",
    "rider": ":material/sports_motorsports:",
}
# Display order for tiles; "rider" = a person on a motorcycle/bicycle (derived from "person")
DISPLAY_ORDER = ["person", "rider", *[c for c in CITY_CLASSES.values() if c != "person"]]
TILE_W = "content"  # tiles size to their text and wrap to new rows on narrow screens
DIRECTION_COLORS = {"down": "#3B82F6", "up": "#F59E0B"}
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
OUTPUT_MAX_AGE_S = 24 * 3600  # annotated videos are deleted after a day


def cleanup_outputs() -> None:
    """Delete annotated videos older than OUTPUT_MAX_AGE_S so outputs/ can't fill the disk."""
    cutoff = time.time() - OUTPUT_MAX_AGE_S
    for f in OUTPUT_DIR.glob("*.mp4"):
        try:
            if f.stat().st_mtime < cutoff:
                f.unlink()
        except OSError:
            pass  # removed by another session, or not ours to delete

st.html("""
<style>
  .block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px; }
  [data-testid="stMetricValue"] { font-weight: 700; }
  [data-testid="stMetric"] { min-width: 130px; }
  [data-testid="stMetricLabel"] p { font-size: 0.85rem; opacity: 0.8; }
  h1 { letter-spacing: -0.02em; }
  .subtitle { opacity: 0.7; margin-top: -0.6rem; font-size: 1.02rem; }
</style>
""")


@st.cache_resource
def result_store() -> dict:
    """Server-side store of finished runs, so results survive a page reload (e.g. a theme switch)."""
    return {}


def current_theme() -> str:
    return (st.context.theme.type or "light") if st.context.theme else "light"


def theme_toggle() -> None:
    is_dark = current_theme() == "dark"
    target = "Light" if is_dark else "Dark"
    icon = ":material/light_mode:" if is_dark else ":material/dark_mode:"
    if st.button("", icon=icon, key="theme_toggle", help=f"Switch to {target.lower()} mode"):
        # Streamlit remembers the chosen theme in localStorage; set it and reload to apply.
        st.html(
            f"""<script>
              const key = 'stActiveTheme-' + window.location.pathname + '-v2';
              window.localStorage.setItem(key, JSON.stringify('{target}'));
              window.location.reload();
            </script>""",
            unsafe_allow_javascript=True,
        )


def style_fig(fig, height: int = 340, legend: bool = True):
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=48, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title=dict(font=dict(size=15)),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
    )
    return fig


def kpi_row(counts: pd.Series) -> None:
    order = [c for c in DISPLAY_ORDER if c in counts.index]
    with st.container(horizontal=True, wrap=True):
        st.metric("Total objects", int(counts.sum()), icon=":material/apps:", border=True, width=TILE_W)
        for name in order:
            st.metric(name.title(), int(counts[name]), icon=CLASS_ICONS.get(name), border=True, width=TILE_W)


def empty_state() -> None:
    steps = [
        (":material/upload_file:", "Upload", "Add a street video (mp4, mov, avi, mkv) or a photo (jpg, png), up to 200 MB."),
        (":material/tune:", "Adjust", "Choose object types, confidence and the counting line in the sidebar."),
        (":material/insights:", "Analyze", "Get counts, trends over time, a heatmap and CSV exports."),
    ]
    cols = st.columns(3)
    for col, (icon, title, text) in zip(cols, steps):
        with col.container(border=True, height="stretch"):
            st.markdown(f"### {icon}")
            st.markdown(f"**{title}**")
            st.caption(text)
    st.caption(":material/lightbulb: Tip: footage from a fixed street or intersection camera gives the best counts.")


# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("## :material/tune: Settings")

    st.markdown("**Detection**")
    model_name = st.selectbox(
        "Model", ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt"], index=1,
        format_func=lambda m: {"yolo11n.pt": "Fast (YOLO11n)", "yolo11s.pt": "Balanced (YOLO11s)",
                               "yolo11m.pt": "Accurate (YOLO11m)"}[m],
        help="Weights download on first use.",
    )
    quality = st.selectbox(
        "Detection quality", list(QUALITY_MODES), index=2, format_func=QUALITY_MODES.get,
        help="Crowded streets need more detail: 'Dense scene' slices the image into overlapping tiles so "
             "small, distant vehicles and people are found. Videos use High resolution in this mode.",
    )
    conf = st.slider("Confidence threshold", 0.1, 0.9, 0.25, 0.05)
    selected = st.multiselect(
        "Objects to detect", list(CITY_CLASSES.values()),
        default=["person", "bicycle", "car", "motorcycle", "bus", "truck"],
    )
    class_ids = [cid for cid, name in CITY_CLASSES.items() if name in selected]

    labels_mode = st.segmented_control("Box labels", ["Auto", "On", "Off"], default="Auto",
                                       help="Auto hides text labels on crowded photos (60+ objects).") or "Auto"
    st.caption(":material/sports_motorsports: People on a motorcycle or bicycle are counted as **riders**, "
               "not pedestrians.")

    st.divider()
    st.markdown("**Video**")
    frame_stride = st.slider("Process every Nth frame", 1, 10, 2, help="Higher = faster, less precise.")
    use_line = st.toggle("Counting line", value=True, help="Count objects crossing a horizontal line.")
    line_pos = st.slider("Line position (% from top)", 5, 95, 60, disabled=not use_line) / 100

    st.divider()
    st.caption(f":material/memory: Running on `{best_device()}`")

# ---------------- Header ----------------
head_left, head_right = st.columns([4, 1], vertical_alignment="center")
with head_left:
    st.title(":material/location_city: City Object Detection")
    st.html('<div class="subtitle">Detect, track and count vehicles and pedestrians in street footage.</div>')
with head_right:
    with st.container(horizontal=True, horizontal_alignment="right"):
        theme_toggle()

upload = st.file_uploader("Upload a video or image", type=["mp4", "mov", "avi", "mkv", "jpg", "jpeg", "png"])

store = result_store()
result = None
file_name = None

if upload is None:
    saved = store.get(st.query_params.get("run", ""))
    if saved is None:
        empty_state()
        st.stop()
    file_name, result = saved
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(f":material/history: Showing saved results for **{file_name}**. Upload a file to run a new analysis.")
        if st.button("Clear", icon=":material/close:", type="tertiary"):
            st.query_params.clear()
            st.rerun()
else:
    if not class_ids:
        st.warning("Select at least one object type in the sidebar.", icon=":material/warning:")
        st.stop()

    data = upload.getvalue()
    is_image = (upload.type or "").startswith("image/") or upload.name.lower().endswith((".jpg", ".jpeg", ".png"))

    # ---------------- Image ----------------
    if is_image:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        with st.spinner("Detecting…"):
            annotated, det = process_image(img, model_name, conf, class_ids, quality,
                                           {"Auto": None, "On": True, "Off": False}[labels_mode])
        kpi_row(det["class"].value_counts())
        left, right = st.columns([3, 2])
        with left.container(border=True):
            st.image(annotated, width="stretch")
        with right:
            if len(det):
                with st.container(border=True):
                    fig = px.bar(det["class"].value_counts().reset_index(), x="class", y="count", color="class",
                                 color_discrete_map=COLOR_MAP, title="Objects by type")
                    st.plotly_chart(style_fig(fig, legend=False).update_layout(xaxis_title=None, yaxis_title=None),
                                    width="stretch")
                st.dataframe(det, width="stretch", hide_index=True)
            else:
                st.info("No objects found. Try lowering the confidence threshold.", icon=":material/search_off:")
        st.stop()

    # ---------------- Video ----------------
    settings_key = hashlib.md5(
        data + repr((model_name, quality, conf, class_ids, frame_stride, use_line, line_pos)).encode()
    ).hexdigest()

    if settings_key in store:
        file_name, result = store[settings_key]
        if st.query_params.get("run") != settings_key:
            st.query_params["run"] = settings_key
    else:
        with st.container(border=True):
            v_left, v_right = st.columns([3, 2], vertical_alignment="center")
            with v_left:
                st.video(data)
            with v_right:
                st.markdown(f"**{upload.name}**")
                st.caption(f"{len(data) / 1e6:.1f} MB · {len(selected)} object types · every {frame_stride} frame(s)")
                run = st.button("Run detection", type="primary", icon=":material/play_arrow:", width="stretch")
        if not run:
            st.stop()

        suffix = Path(upload.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            src = tmp.name
        # Name by the result hash, not the upload name, so two users uploading
        # "video.mp4" never overwrite (or see) each other's output.
        cleanup_outputs()
        out_path = OUTPUT_DIR / f"{settings_key}.mp4"

        with st.container(border=True):
            progress = st.progress(0.0, text="Starting…")
            preview = st.empty()

        def on_frame(i: int, total: int, frame_rgb: np.ndarray) -> None:
            frac = min(1.0, i / total) if total else 0.0
            progress.progress(frac, text=f"Processing frame {i:,} / {total:,}")
            preview.image(frame_rgb, caption="Live preview", width="stretch")

        try:
            new_result = process_video(
                src, model_name, conf, class_ids, frame_stride,
                line_pos if use_line else None, out_path, on_frame,
                quality="fast" if quality == "fast" else "high",
            )
        finally:
            Path(src).unlink(missing_ok=True)
        while len(store) >= 10:  # keep memory bounded
            store.pop(next(iter(store)))
        store[settings_key] = (upload.name, new_result)
        st.query_params["run"] = settings_key
        st.rerun()

# ---------------- Video results ----------------
det = result.detections
tracked = det.dropna(subset=["track_id"])
line_on = result.line_pos is not None

if det.empty:
    st.warning("No objects detected. Try lowering the confidence threshold or selecting more object types.",
               icon=":material/search_off:")
    st.stop()

unique = tracked.groupby("class")["track_id"].nunique()
per_frame = det.groupby("frame").size()

st.subheader("Summary")
kpi_row(unique)
with st.container(horizontal=True, wrap=True):
    st.metric("Video length", f"{result.duration_s:.1f} s", icon=":material/schedule:", border=True, width=TILE_W)
    st.metric("Resolution", f"{result.width}×{result.height}", icon=":material/aspect_ratio:", border=True,
              width=TILE_W)
    st.metric("Peak in one frame", int(per_frame.max()), icon=":material/groups:", border=True, width=TILE_W)
    st.metric("Line crossings", len(result.crossings) if line_on else "—", icon=":material/swap_vert:",
              border=True, width=TILE_W)

tab_overview, tab_time, tab_heat, tab_data = st.tabs([
    ":material/movie: Video & breakdown", ":material/show_chart: Over time",
    ":material/local_fire_department: Heatmap", ":material/table_chart: Data",
])

with tab_overview:
    left, right = st.columns([3, 2])
    with left:
        with st.container(border=True):
            if result.output_video and result.output_video.exists():
                video_bytes = result.output_video.read_bytes()
                st.video(video_bytes)
                download_name = f"{Path(file_name).stem}_detected.mp4" if file_name else result.output_video.name
                st.download_button("Download annotated video", video_bytes, download_name, "video/mp4",
                                   icon=":material/download:")
            else:
                st.info("Annotated video is no longer available.")
    with right:
        with st.container(border=True):
            fig = px.bar(unique.reset_index(name="count"), x="class", y="count", color="class",
                         color_discrete_map=COLOR_MAP, title="Unique objects by type")
            st.plotly_chart(style_fig(fig, height=300, legend=False).update_layout(xaxis_title=None, yaxis_title=None),
                            width="stretch")
        if line_on and len(result.crossings):
            with st.container(border=True):
                cross = result.crossings.groupby(["class", "direction"]).size().reset_index(name="count")
                fig = px.bar(cross, x="class", y="count", color="direction", barmode="group",
                             title="Line crossings by direction", color_discrete_map=DIRECTION_COLORS)
                st.plotly_chart(style_fig(fig, height=300).update_layout(xaxis_title=None, yaxis_title=None),
                                width="stretch")
        elif line_on:
            st.info("No objects crossed the counting line.", icon=":material/info:")

with tab_time:
    bin_s = st.segmented_control("Time bucket", options=[1, 2, 5, 10, 30, 60], default=1,
                                 format_func=lambda s: f"{s}s") or 1
    t = tracked.assign(bucket=(tracked["time_s"] // bin_s) * bin_s)
    over_time = t.groupby(["bucket", "class"])["track_id"].nunique().reset_index(name="objects")
    with st.container(border=True):
        fig = px.line(over_time, x="bucket", y="objects", color="class", color_discrete_map=COLOR_MAP,
                      markers=True, title="Objects visible over time")
        st.plotly_chart(style_fig(fig).update_layout(xaxis_title="Time (s)", yaxis_title="Unique objects"),
                        width="stretch")
    if line_on and len(result.crossings):
        cum = result.crossings.sort_values("time_s").assign(n=1)
        cum["cumulative"] = cum.groupby("class")["n"].cumsum()
        with st.container(border=True):
            fig = px.line(cum, x="time_s", y="cumulative", color="class", color_discrete_map=COLOR_MAP,
                          line_shape="hv", title="Cumulative line crossings")
            st.plotly_chart(style_fig(fig).update_layout(xaxis_title="Time (s)", yaxis_title="Crossings"),
                            width="stretch")

with tab_heat:
    heat = cv2.GaussianBlur(result.heatmap, (0, 0), sigmaX=max(result.width, result.height) / 60)
    with st.container(border=True):
        st.caption("Where objects appear most often across the whole video (object centres).")
        if heat.max() > 0 and result.sample_frame is not None:
            norm = (heat / heat.max() * 255).astype(np.uint8)
            colored = cv2.cvtColor(cv2.applyColorMap(norm, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
            alpha = (norm.astype(np.float32) / 255 * 0.6)[..., None]
            overlay = (result.sample_frame * (1 - alpha) + colored * alpha).astype(np.uint8)
            st.image(overlay, width="stretch")
        else:
            st.info("Not enough detections for a heatmap.")

with tab_data:
    summary = (
        tracked.groupby(["track_id", "class"])
        .agg(first_seen_s=("time_s", "min"), last_seen_s=("time_s", "max"), avg_confidence=("confidence", "mean"))
        .reset_index()
    )
    summary["track_id"] = summary["track_id"].astype(int)
    summary["seen_for_s"] = (summary["last_seen_s"] - summary["first_seen_s"]).round(2)
    summary["avg_confidence"] = summary["avg_confidence"].round(3)
    st.markdown("**Per-object summary**")
    st.dataframe(
        summary, width="stretch", hide_index=True,
        column_config={
            "track_id": st.column_config.NumberColumn("ID", format="%d"),
            "class": "Type",
            "first_seen_s": st.column_config.NumberColumn("First seen (s)", format="%.2f"),
            "last_seen_s": st.column_config.NumberColumn("Last seen (s)", format="%.2f"),
            "avg_confidence": st.column_config.ProgressColumn("Avg confidence", min_value=0.0, max_value=1.0,
                                                              format="%.2f"),
            "seen_for_s": st.column_config.NumberColumn("Visible for (s)", format="%.2f"),
        },
    )
    with st.container(horizontal=True):
        st.download_button("Object summary (CSV)", summary.to_csv(index=False), "objects.csv", "text/csv",
                           icon=":material/download:")
        st.download_button("All detections (CSV)", det.to_csv(index=False), "detections.csv", "text/csv",
                           icon=":material/download:")
        if len(result.crossings):
            st.download_button("Line crossings (CSV)", result.crossings.to_csv(index=False), "crossings.csv",
                               "text/csv", icon=":material/download:")
