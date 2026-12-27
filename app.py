"""Beginner-friendly photo and video face blurring."""
import hashlib
from pathlib import Path
import tempfile

import cv2
import numpy as np
import streamlit as st

from face_core.search import scan_faces
from face_core.pipeline import process_video_auto_blur, process_video_selective
from face_core.media import FaceEngine, apply_face_effect, export_video

st.set_page_config(page_title="Face Blur Studio", page_icon="🫥", layout="centered")


def clear_upload():
    folder = st.session_state.pop("upload_folder", None)
    if folder is not None:
        folder.cleanup()
    for key in ("upload_hash", "upload_path", "face_scan", "face_db", "scan_settings",
                "group_threshold", "generation", "result"):
        st.session_state.pop(key, None)


def set_upload(upload):
    data = upload.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    if st.session_state.get("upload_hash") != digest:
        clear_upload()
        folder = tempfile.TemporaryDirectory()
        path = Path(folder.name) / ("input" + Path(upload.name).suffix.lower())
        path.write_bytes(data)
        st.session_state.upload_folder = folder
        st.session_state.upload_path = str(path)
        st.session_state.upload_hash = digest
    return Path(st.session_state.upload_path)


def settings_panel():
    with st.expander("Advanced settings · optional"):
        st.caption("Default settings work for most videos. Change these only if needed.")
        st.markdown("#### Face search")
        density = st.slider("Scan density (frames per second)", 0.5, 5.0, 3.0, 0.5,
                            help="Higher checks more moments and takes longer.")
        confidence = st.slider("Minimum face confidence", 0.55, 0.90, 0.65, 0.01,
                               help="Lower finds more possible faces. Higher can miss faint faces.")
        threshold = st.slider("Grouping strictness", 0.30, 0.65, 0.45, 0.01,
                              help="Lower groups angles more easily. Higher keeps similar faces separate.")
        st.markdown("#### Blur appearance")
        style = st.selectbox("Style", ["Gaussian blur", "Pixelate"])
        shape = st.selectbox("Shape", ["Rounded", "Rectangle", "Oval"])
        strength = st.slider("Strength", 20, 100, 90,
                             help="Higher makes facial details harder to see.")
        padding = st.slider("Extra space around face (%)", 0, 60, 25,
                            help="Higher covers more around the face.")
        feather = st.slider("Soft edge (%)", 0, 50, 10,
                            help="Higher softens the edge of the blur.")
        st.markdown("#### Video coverage")
        hold = st.slider("Extra coverage before and after (seconds)", 0.5, 1.0, 0.5, 0.1,
                         help="Higher keeps blur longer when detection briefly drops.")
        gap = st.slider("Fill detection gaps up to (seconds)", 1.25, 2.0, 1.25, 0.25,
                        help="Higher fills longer gaps and may cover extra areas.")
    appearance = dict(style=style, shape=shape, strength=strength,
                      padding=padding / 100, feather=feather / 100)
    tracking = dict(padding_seconds=hold, max_gap_seconds=gap)
    return (density, confidence), threshold, appearance, tracking


def show_scan(path, scan_settings, threshold):
    existing = st.session_state.get("face_scan")
    if existing is not None and st.session_state.get("scan_settings") != scan_settings:
        st.info("Search settings changed. Search again to apply them.")
    if st.button("1. Find faces" if existing is None else "Search faces again", type="primary"):
        progress = st.progress(0.0, text="Searching for faces…")
        try:
            density, confidence = scan_settings
            scan = scan_faces(path, density, confidence,
                              lambda p: progress.progress(p, text=f"Searching… {int(p * 100)}%"))
            db = scan.group(threshold)
            st.session_state.face_scan = scan
            st.session_state.face_db = db
            st.session_state.scan_settings = scan_settings
            st.session_state.group_threshold = threshold
            st.session_state.generation = st.session_state.get("generation", 0) + 1
            st.session_state.pop("result", None)
        except Exception as exc:
            st.error(f"Face search failed: {exc}")
        finally:
            progress.empty()
    db = st.session_state.get("face_db")
    if db is None or st.session_state.get("scan_settings") != scan_settings:
        return None
    if st.session_state.group_threshold != threshold:
        if st.button("Update groups without searching again"):
            st.session_state.face_db = st.session_state.face_scan.group(threshold)
            st.session_state.group_threshold = threshold
            st.session_state.generation += 1
            st.session_state.pop("result", None)
            st.rerun()
        st.info("Update groups to apply the new strictness.")
        return None
    return db


def choose_faces(db, keep):
    if not db.faces:
        st.warning("No faces found. Try a higher scan density or lower confidence in Advanced settings.")
        return None
    generation = st.session_state.generation
    st.subheader("2. Choose people to keep clear" if keep else "2. Choose people to blur")
    st.caption("Tick the matching photos. If one person appears twice, you can merge their entries below.")
    selected = []
    columns = st.columns(3)
    for i, face in enumerate(db.faces):
        with columns[i % 3]:
            st.image(cv2.cvtColor(face.thumbnail, cv2.COLOR_BGR2RGB), width=110)
            if st.checkbox(f"Person {face.face_id}", key=f"person_{generation}_{face.face_id}"):
                selected.append(face.face_id)
    if len(db.faces) > 1:
        with st.expander("Merge duplicate people"):
            ids = st.multiselect("Select entries belonging to the same person",
                                 [f.face_id for f in db.faces],
                                 format_func=lambda i: f"Person {i}", key=f"merge_{generation}")
            if st.button("Merge entries", disabled=len(ids) < 2):
                db.merge_faces(ids)
                st.session_state.generation += 1
                st.session_state.pop("result", None)
                st.rerun()
    return selected


def render_video(path, appearance, tracking, db, selected, keep, confidence):
    progress = st.progress(0.0, text="Preparing video…")
    try:
        with tempfile.TemporaryDirectory() as folder:
            silent, final = Path(folder) / "silent.mp4", Path(folder) / "result.mp4"
            callback = lambda p: progress.progress(min(0.9, p * 0.9),
                                                   text=f"Covering faces… {int(p * 100)}%")
            if db is None:
                process_video_auto_blur(path, silent, progress_callback=callback,
                                        blur_options=appearance, tracking_options=tracking,
                                        detection_confidence=confidence)
            else:
                process_video_selective(path, silent, db, selected, progress_callback=callback,
                                        blur_uncertain=True, keep_selected=keep,
                                        blur_options=appearance, tracking_options=tracking)
            progress.progress(0.93, text="Encoding video and audio…")
            audio = export_video(path, silent, final)
            return final.read_bytes(), audio
    finally:
        progress.empty()


def photo_view(path, appearance, confidence):
    key = (st.session_state.upload_hash, tuple(appearance.items()), confidence)
    if st.button("Blur photo", type="primary"):
        try:
            with st.spinner("Finding and blurring faces…"):
                frame = cv2.imread(str(path))
                if frame is None:
                    raise ValueError("Could not read this photo.")
                detections = FaceEngine(detection_confidence=confidence).detect(frame)
                for face in detections:
                    apply_face_effect(frame, face.box, appearance)
                ok, encoded = cv2.imencode(".png", frame)
                if not ok:
                    raise RuntimeError("Could not save the photo.")
                st.session_state.result = (key, encoded.tobytes(), len(detections))
        except Exception as exc:
            st.error(f"Photo processing failed: {exc}")
    result = st.session_state.get("result")
    if result and result[0] == key:
        _, image, count = result
        st.success(f"Blurred {count} detected face(s).")
        if count == 0:
            st.warning("No faces detected. Check the photo before sharing.")
        st.image(image, caption="Blurred photo")
        st.download_button("Download photo", image, "blurred_photo.png", "image/png")


def main():
    st.title("🫥 Face Blur Studio")
    st.write("Upload a photo or video and choose what to blur.")
    st.caption("Files are processed on the hosting server. Always review the result before sharing.")
    st.subheader("1. Upload your file")
    upload = st.file_uploader("Photo or video", type=["jpg", "jpeg", "png", "bmp", "mp4", "mov", "webm", "mkv", "avi"])
    if upload is None:
        if "upload_folder" in st.session_state:
            clear_upload()
        return
    path = set_upload(upload)
    photo = path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
    if photo:
        st.image(upload.getvalue(), caption="Original photo")
    else:
        st.video(upload.getvalue())
        mode = st.radio("What should be blurred?", ["Everyone", "Choose who to blur", "Keep selected people clear"],
                        horizontal=True)
    scan_settings, threshold, appearance, tracking = settings_panel()
    if photo:
        photo_view(path, appearance, scan_settings[1])
        return
    db, selected, keep = None, [], mode == "Keep selected people clear"
    if mode != "Everyone":
        if keep:
            st.info("Only confidently matched selected people are kept clear. Uncertain faces are blurred.")
        db = show_scan(path, scan_settings, threshold)
        if db is None:
            return
        selected = choose_faces(db, keep)
        if not selected:
            st.caption("Select at least one person to continue.")
            return
    st.subheader("3. Create your video" if db is not None else "2. Create your video")
    key = (st.session_state.upload_hash, mode, st.session_state.get("generation") if db else None,
           tuple(selected), tuple(appearance.items()), tuple(tracking.items()),
           scan_settings if db else scan_settings[1], threshold if db else None)
    if st.button("Start blurring", type="primary"):
        try:
            data, audio = render_video(path, appearance, tracking, db, selected, keep, scan_settings[1])
            st.session_state.result = (key, data, audio)
        except Exception as exc:
            st.error(f"Video processing failed: {exc}")
    result = st.session_state.get("result")
    if result and result[0] == key:
        _, data, audio = result
        st.success("Video ready." + (" Original audio retained." if audio else ""))
        st.warning("Review the whole video before sharing. Face detection can miss faces.")
        st.video(data)
        st.download_button("Download video", data, "blurred_video.mp4", "video/mp4")


if __name__ == "__main__":
    with st.sidebar:
        st.markdown("### Help")
        st.markdown("[Report a bug on GitHub](https://github.com/ANAYMISHRA1208/face-blur-app/issues/new)")
        st.caption("Do not attach private photos or videos to public issues.")
        if st.button("Check app components"):
            try:
                FaceEngine(recognition=True).detect(np.zeros((320, 320, 3), np.uint8))
                import imageio_ffmpeg
                imageio_ffmpeg.get_ffmpeg_exe()
                st.success("Face models and video encoder are ready.")
            except Exception as exc:
                st.error(f"Check failed: {exc}")
    main()
