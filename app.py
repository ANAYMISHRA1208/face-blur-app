"""Streamlit interface for Face Blur Studio."""
import hashlib
from pathlib import Path
import tempfile

import cv2
import numpy as np
import streamlit as st

from tracker import extract_unique_faces, process_video_auto_blur, process_video_selective
from utils import FaceEngine, apply_blur, expand_box, export_video

st.set_page_config(page_title="Face Blur Studio", page_icon="🫥", layout="wide")


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def blur_photo(data, intensity, pixelate):
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Could not read this image.")
    engine = FaceEngine()
    detections = engine.detect(frame)
    for detection in detections:
        apply_blur(frame, expand_box(detection.box, frame.shape), intensity, pixelate)
    ok, encoded = cv2.imencode(".png", frame)
    if not ok:
        raise RuntimeError("Could not encode the output image.")
    return encoded.tobytes(), len(detections)


def render_video(input_path, folder, intensity, pixelate, progress, db=None, selected=None, blur_uncertain=True):
    silent = Path(folder) / "silent.mp4"
    final = Path(folder) / "result.mp4"
    callback = lambda p: progress.progress(min(0.9, p * 0.9), text=f"Processing frames… {int(p * 100)}%")
    if db is None:
        process_video_auto_blur(input_path, silent, intensity, pixelate, callback)
    else:
        process_video_selective(input_path, silent, db, selected, intensity, pixelate, callback,
                                blur_uncertain=blur_uncertain)
    progress.progress(0.92, text="Encoding video and audio…")
    audio = export_video(input_path, silent, final)
    result = final.read_bytes()
    progress.progress(1.0, text="Complete")
    return result, audio


def show_video(result, key):
    data, audio = result
    st.success("Video ready." + (" Original audio retained." if audio else " Source has no audio track."))
    st.video(data)
    st.download_button("Download video", data, "blurred_video.mp4", "video/mp4", key=key)


def automatic(intensity, pixelate):
    st.header("Automatic blur")
    st.write("Blur every detected face in a photo or video.")
    kind = st.radio("File type", ["Photo", "Video"], horizontal=True)
    if kind == "Photo":
        uploaded = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png", "bmp"], key="auto_photo")
        if uploaded is None:
            return
        data = uploaded.getvalue()
        key = (fingerprint(data), intensity, pixelate)
        if st.button("Blur photo"):
            try:
                with st.spinner("Detecting and blurring faces…"):
                    result, count = blur_photo(data, intensity, pixelate)
                st.session_state.auto_photo_result = (key, result, count)
            except Exception as exc:
                st.error(f"Photo processing failed: {exc}")
        saved = st.session_state.get("auto_photo_result")
        if saved and saved[0] == key:
            _, result, count = saved
            st.success(f"Detected and blurred {count} face(s).")
            left, right = st.columns(2)
            left.image(data, caption="Original")
            right.image(result, caption="Blurred")
            st.download_button("Download photo", result, "blurred_photo.png", "image/png")
    else:
        uploaded = st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "mkv"], key="auto_video")
        if uploaded is None:
            return
        data = uploaded.getvalue()
        key = (fingerprint(data), intensity, pixelate)
        if st.button("Blur video"):
            progress = st.progress(0.0)
            try:
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / ("input" + Path(uploaded.name).suffix.lower())
                    path.write_bytes(data)
                    result = render_video(path, folder, intensity, pixelate, progress)
                st.session_state.auto_video_result = (key, result)
            except Exception as exc:
                st.error(f"Video processing failed: {exc}")
        saved = st.session_state.get("auto_video_result")
        if saved and saved[0] == key:
            show_video(saved[1], "download_auto_video")


def clear_selective():
    holder = st.session_state.pop("selective_folder", None)
    if holder is not None:
        holder.cleanup()
    for key in ("selective_hash", "selective_path", "face_db", "scan_settings",
                "selective_result", "scan_generation"):
        st.session_state.pop(key, None)


def selective(intensity, pixelate):
    st.header("Selective blur")
    st.write("Scan a video, then choose which detected people to blur.")
    st.caption("Face matching can miss or confuse people. Review the entire result before sharing.")
    uploaded = st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "mkv"], key="selective_video")
    if uploaded is None:
        if "selective_folder" in st.session_state:
            clear_selective()
        return
    data = uploaded.getvalue()
    digest = fingerprint(data)
    if st.session_state.get("selective_hash") != digest:
        clear_selective()
        holder = tempfile.TemporaryDirectory()
        path = Path(holder.name) / ("input" + Path(uploaded.name).suffix.lower())
        path.write_bytes(data)
        st.session_state.selective_folder = holder
        st.session_state.selective_path = str(path)
        st.session_state.selective_hash = digest

    left, right = st.columns(2)
    interval = left.slider("Scan interval (frames)", 1, 3, 2)
    threshold = right.slider("Match threshold after gaps", 0.30, 0.65, 0.45, 0.01)
    st.caption("Continuous tracking helps keep changing angles together. A lower threshold may merge more entries after a gap.")
    detection_confidence = st.slider("Detection confidence (lower finds more faces)", 0.55, 0.90, 0.65, 0.01)
    settings = (interval, threshold, detection_confidence)
    if st.button("1. Scan for faces"):
        progress = st.progress(0.0, text="Scanning…")
        try:
            db = extract_unique_faces(
                st.session_state.selective_path, interval, threshold,
                lambda p: progress.progress(min(1.0, p), text=f"Scanning… {int(p * 100)}%"),
                detection_confidence=detection_confidence,
            )
            st.session_state.face_db = db
            st.session_state.scan_settings = settings
            st.session_state.scan_generation = st.session_state.get("scan_generation", 0) + 1
            st.session_state.pop("selective_result", None)
            if not db.faces:
                st.warning("No faces found. Try scanning more frequently.")
        except Exception as exc:
            st.error(f"Scan failed: {exc}")
    db = st.session_state.get("face_db")
    if db is None or not db.faces:
        return
    if st.session_state.get("scan_settings") != settings:
        st.info("Scan again to apply the changed scan settings.")
        return
    st.subheader("2. Choose faces to blur")
    generation = st.session_state.scan_generation
    selected = []
    columns = st.columns(4)
    for index, face in enumerate(db.faces):
        with columns[index % 4]:
            st.image(cv2.cvtColor(face.thumbnail, cv2.COLOR_BGR2RGB), caption=f"Person {face.face_id}")
            if st.checkbox(f"Blur Person {face.face_id}", key=f"select_{generation}_{face.face_id}"):
                selected.append(face.face_id)
    if len(db.faces) > 1:
        with st.expander("Merge duplicate face entries"):
            st.caption("Select entries you recognize as the same person. Merging resets the blur selections.")
            duplicates = st.multiselect(
                "Entries to merge", [face.face_id for face in db.faces],
                format_func=lambda face_id: f"Person {face_id}",
                key=f"merge_{generation}",
            )
            if st.button("Merge selected entries", disabled=len(duplicates) < 2):
                db.merge_faces(duplicates)
                st.session_state.scan_generation += 1
                st.session_state.pop("selective_result", None)
                st.rerun()
    blur_uncertain = st.checkbox("Also blur faces that cannot be confidently matched", value=True)
    st.caption("Extra coverage may blur additional faces. Review the exported video frame by frame when privacy matters.")
    st.subheader("3. Export video")
    result_key = (digest, generation, tuple(selected), intensity, pixelate, blur_uncertain)
    if st.button("Apply selective blur", disabled=not selected):
        progress = st.progress(0.0)
        try:
            with tempfile.TemporaryDirectory() as folder:
                result = render_video(st.session_state.selective_path, folder, intensity, pixelate,
                                      progress, db, selected, blur_uncertain)
            st.session_state.selective_result = (result_key, result)
        except Exception as exc:
            st.error(f"Video processing failed: {exc}")
    saved = st.session_state.get("selective_result")
    if saved and saved[0] == result_key:
        show_video(saved[1], "download_selective_video")


def main():
    st.title("🫥 Face Blur Studio")
    st.caption("Blur faces in photos and videos.")
    st.caption("When hosted online, uploaded media is processed on the hosting server.")
    mode = st.sidebar.radio("Mode", ["Automatic blur", "Selective blur"])
    st.sidebar.header("Blur settings")
    intensity = st.sidebar.select_slider("Intensity", ["low", "medium", "high"], value="high")
    pixelate = st.sidebar.checkbox("Use pixelation")
    st.sidebar.markdown("[Report a bug on GitHub](https://github.com/ANAYMISHRA1208/face-blur-app/issues/new)")
    st.sidebar.caption("Please avoid attaching private photos or videos to public issues.")
    if st.sidebar.button("Run diagnostics"):
        try:
            with st.spinner("Checking face models and video encoder…"):
                engine = FaceEngine(recognition=True)
                engine.detect(np.zeros((320, 320, 3), dtype=np.uint8))
                import imageio_ffmpeg
                imageio_ffmpeg.get_ffmpeg_exe()
            st.sidebar.success("Face models and video encoder loaded successfully.")
        except Exception as exc:
            st.sidebar.error(f"Diagnostics failed: {exc}")

    if mode == "Automatic blur":
        automatic(intensity, pixelate)
    else:
        selective(intensity, pixelate)


if __name__ == "__main__":
    main()

