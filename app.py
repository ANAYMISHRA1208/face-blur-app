"""Face Blur Studio — guided photo and video editing workspace."""
import hashlib
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np
import streamlit as st

from face_runtime import load_runtime
import studio_ui as ui
from studio_ui import t

runtime = load_runtime()
FaceEngine = runtime.media.FaceEngine
apply_face_effect = runtime.media.apply_face_effect
thumbnail = runtime.media.thumbnail
process_video_auto_blur = runtime.pipeline.process_video_auto_blur
process_video_selective = runtime.pipeline.process_video_selective
scan_faces = runtime.search.scan_faces
has_audio = runtime.stream_writer.has_audio

st.set_page_config(page_title="Face Blur Studio", page_icon="🎞️", layout="wide",
                   initial_sidebar_state="collapsed")


def progress_reporter(widget, label, scale=1.0):
    """Limit browser updates without skipping any video work."""
    last = 0.0

    def report(value):
        nonlocal last
        now = time.monotonic()
        if value >= 1 or now - last >= 0.35:
            widget.progress(min(1.0, value * scale), text=label)
            last = now

    return report


def clear_upload():
    folder = st.session_state.pop("upload_folder", None)
    if folder is not None:
        folder.cleanup()
    for key in ("upload_id", "upload_hash", "upload_path", "face_scan", "face_db", "scan_settings",
                "group_threshold", "generation", "photo_faces", "photo_scan_key", "result"):
        st.session_state.pop(key, None)


def set_upload(upload):
    upload_id = getattr(upload, "file_id", None)
    if upload_id is not None and st.session_state.get("upload_id") == upload_id:
        return Path(st.session_state.upload_path)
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
    st.session_state.upload_id = upload_id
    return Path(st.session_state.upload_path)


def show_scan(path, scan_settings, threshold):
    existing = st.session_state.get("face_scan")
    changed = existing is not None and st.session_state.get("scan_settings") != scan_settings
    if changed:
        st.info(t("Search settings changed. Find faces again to apply them.",
                  "Search settings badli hain. Apply karne ke liye faces dobara dhoondo."))
    if st.button(t("Find faces" if existing is None else "Find faces again",
                   "Faces dhoondo" if existing is None else "Faces dobara dhoondo"),
                 type="primary", use_container_width=True):
        progress = st.progress(0.0, text=t("Searching for faces…", "Faces dhoondh rahe hain…"))
        try:
            density, confidence = scan_settings
            scan = scan_faces(path, density, confidence,
                              progress_reporter(progress, t("Searching for faces…", "Faces dhoondh rahe hain…")))
            db = scan.group(threshold)
            st.session_state.face_scan = scan
            st.session_state.face_db = db
            st.session_state.scan_settings = scan_settings
            st.session_state.group_threshold = threshold
            st.session_state.generation = st.session_state.get("generation", 0) + 1
            st.session_state.pop("result", None)
        except Exception as exc:
            st.error(t("Face search failed", "Face search nahi ho payi") + f" · {exc}")
        finally:
            progress.empty()
    db = st.session_state.get("face_db")
    if db is None or st.session_state.get("scan_settings") != scan_settings:
        return None
    if st.session_state.group_threshold != threshold:
        st.info(t("Grouping changed. Update the groups using the saved search.",
                  "Grouping badli hai. Saved search se groups update karo."))
        if st.button(t("Update groups", "Groups update karo")):
            st.session_state.face_db = st.session_state.face_scan.group(threshold)
            st.session_state.group_threshold = threshold
            st.session_state.generation += 1
            st.session_state.pop("result", None)
            st.rerun()
        return None
    return db


def choose_video_faces(db, keep):
    if not db.faces:
        st.warning(t("No faces found. Try a higher scan density or lower face confidence in Advanced settings.",
                     "Koi face nahi mila. Advanced settings mein scan density badhao ya confidence kam karo."))
        return None
    ui.heading(3, t("Pick people", "Log chuno"),
               t("Tick the photos of the people you want to keep clear." if keep else "Tick the photos of the people you want to blur.",
                 "Jinhe clear rakhna hai unki photos tick karo." if keep else "Jinhe blur karna hai unki photos tick karo."))
    generation = st.session_state.generation
    selected = []
    columns = st.columns(3)
    for index, face in enumerate(db.faces):
        with columns[index % 3]:
            st.image(cv2.cvtColor(face.thumbnail, cv2.COLOR_BGR2RGB), width=110)
            if st.checkbox(t("Person", "Person") + f" {face.face_id}",
                           key=f"person_{generation}_{face.face_id}"):
                selected.append(face.face_id)
    if len(db.faces) > 1:
        with st.expander(t("Same person shown twice?", "Ek hi person do baar dikh raha hai?")):
            st.caption(t("Select the entries that belong to the same person, then merge them.",
                         "Ek hi insaan ki entries chuno, phir unhe merge karo."))
            ids = st.multiselect(t("Entries to merge", "Merge karne wali entries"),
                                 [f.face_id for f in db.faces], format_func=lambda i: t("Person", "Person") + f" {i}",
                                 key=f"merge_{generation}")
            if st.button(t("Merge entries", "Entries merge karo"), disabled=len(ids) < 2):
                db.merge_faces(ids)
                st.session_state.generation += 1
                st.session_state.pop("result", None)
                st.rerun()
    return selected


def choose_photo_faces(path, confidence, keep):
    scan_key = (st.session_state.upload_hash, confidence)
    if st.button(t("Find faces in photo", "Photo mein faces dhoondo"), type="primary", use_container_width=True):
        try:
            with st.spinner(t("Finding faces…", "Faces dhoondh rahe hain…")):
                frame = cv2.imread(str(path))
                if frame is None:
                    raise ValueError("Could not read the photo.")
                faces = FaceEngine(detection_confidence=confidence).detect(frame)
                st.session_state.photo_faces = [(f.box, thumbnail(frame, f.box)) for f in faces]
                st.session_state.photo_scan_key = scan_key
                st.session_state.generation = st.session_state.get("generation", 0) + 1
                st.session_state.pop("result", None)
        except Exception as exc:
            st.error(t("Face search failed", "Face search nahi ho payi") + f" · {exc}")
    if st.session_state.get("photo_scan_key") != scan_key:
        return None
    faces = st.session_state.photo_faces
    if not faces:
        st.warning(t("No faces found. Try lowering face confidence in Advanced settings.",
                     "Koi face nahi mila. Advanced settings mein face confidence kam karke dekho."))
        return None
    ui.heading(3, t("Pick faces", "Faces chuno"),
               t("Tick faces to keep clear." if keep else "Tick faces to blur.",
                 "Clear rakhne wale faces tick karo." if keep else "Blur karne wale faces tick karo."))
    selected = []
    columns = st.columns(3)
    for i, (_, image) in enumerate(faces):
        with columns[i % 3]:
            st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), width=110)
            if st.checkbox(t("Face", "Face") + f" {i + 1}", key=f"photo_{st.session_state.generation}_{i}"):
                selected.append(i)
    return selected


def render_video(path, appearance, tracking, db, selected, keep, confidence):
    progress = st.progress(0.0, text=t("Preparing video…", "Video taiyaar ho raha hai…"))
    try:
        with tempfile.TemporaryDirectory() as folder:
            final = Path(folder) / "result.mp4"
            callback = progress_reporter(progress, t("Blurring faces…", "Faces blur ho rahe hain…"), 0.98)
            if db is None:
                process_video_auto_blur(path, final, progress_callback=callback, direct_export=True,
                                        blur_options=appearance, tracking_options=tracking,
                                        detection_confidence=confidence)
            else:
                process_video_selective(path, final, db, selected, progress_callback=callback,
                                        blur_uncertain=keep, keep_selected=keep, direct_export=True,
                                        blur_options=appearance, tracking_options=tracking,
                                        scan=st.session_state.get("face_scan"))
            progress.progress(0.99, text=t("Encoding video and audio…", "Video aur audio save ho rahe hain…"))
            audio = has_audio(path)
            return final.read_bytes(), audio
    finally:
        progress.empty()


def render_photo(path, appearance, confidence, selected, mode):
    frame = cv2.imread(str(path))
    if frame is None:
        raise ValueError("Could not read the photo.")
    if mode == "all":
        boxes = [face.box for face in FaceEngine(detection_confidence=confidence).detect(frame)]
    else:
        faces = st.session_state.photo_faces
        boxes = [box for i, (box, _) in enumerate(faces)
                 if (i in selected if mode == "choose" else i not in selected)]
    for box in boxes:
        apply_face_effect(frame, box, appearance)
    ok, encoded = cv2.imencode(".png", frame)
    if not ok:
        raise RuntimeError("Could not save the photo.")
    return encoded.tobytes(), len(boxes)


def workspace():
    ui.heading(1, t("Add your file", "Apni file add karo"),
               t("Choose a photo or video to work on.", "Jis photo ya video ko blur karna hai, use chuno."))
    upload = st.file_uploader(t("Upload photo or video", "Photo ya video upload karo"),
                              type=["jpg", "jpeg", "png", "bmp", "mp4", "mov", "webm", "mkv", "avi"],
                              label_visibility="collapsed", key="media_upload")
    if upload is None and "upload_folder" in st.session_state:
        clear_upload()
    path = set_upload(upload) if upload is not None else None
    photo = path is not None and path.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")
    if path is not None:
        st.caption(t("File added", "File add ho gayi") + " · " + upload.name)
        if st.checkbox(t("Preview original file", "Original file dekho"), key="show_original"):
            if photo:
                st.image(upload.getvalue())
            else:
                st.video(upload.getvalue())
    ui.heading(2, t("Choose what to blur", "Kya blur karna hai?"),
               t("The recommended choice hides every detected face.",
                 "Recommended option mein milne wale sab faces blur honge."))
    mode = ui.mode_picker()
    with st.container(border=True, key="appearance_panel"):
        look = ui.appearance_panel()
    scan_settings, threshold, edges, tracking = ui.advanced(photo=photo)
    appearance = {**look, **edges}
    if path is None:
        st.caption(t("Add a file above to start.", "Shuru karne ke liye upar file add karo."))
        return 1, mode
    db, selected = None, []
    if mode != "all":
        if mode == "keep":
            st.info(t("Only confident matches for your selection stay clear. Review the result carefully.",
                      "Sirf pakke matches clear rahenge. Result dhyan se check karo."))
        if photo:
            selected = choose_photo_faces(path, scan_settings[1], mode == "keep")
        else:
            db = show_scan(path, scan_settings, threshold)
            if db is None:
                return 2, mode
            selected = choose_video_faces(db, mode == "keep")
        if not selected:
            st.caption(t("Pick at least one face to continue.", "Aage badhne ke liye kam se kam ek face chuno."))
            return 2, mode
    ui.heading(3, t("Create your result", "Result banao"),
               t("Process the file, review it, then download.", "File process karo, result dekho, phir download karo."))
    key = (st.session_state.upload_hash, mode, st.session_state.get("generation") if mode != "all" else None,
           tuple(selected), tuple(appearance.items()), tuple(tracking.items()),
           scan_settings if mode != "all" else scan_settings[1], threshold if mode != "all" else None)
    if st.button(t("Create blurred photo" if photo else "Create blurred video",
                   "Blur photo banao" if photo else "Blur video banao"),
                 type="primary", use_container_width=True):
        try:
            if photo:
                with st.spinner(t("Blurring photo…", "Photo blur ho rahi hai…")):
                    data, count = render_photo(path, appearance, scan_settings[1], selected, mode)
                st.session_state.result = (key, data, count)
            else:
                data, audio = render_video(path, appearance, tracking, db, selected, mode == "keep", scan_settings[1])
                st.session_state.result = (key, data, audio)
        except Exception as exc:
            st.error(t("Processing failed", "Processing nahi ho payi") + f" · {exc}")
    result = st.session_state.get("result")
    if result and result[0] == key:
        _, data, detail = result
        st.success(t("Your result is ready. Check it before sharing.", "Result ready hai. Share karne se pehle check karo."))
        st.warning(t("Face detection can miss faces. Review the entire result for privacy.",
                     "Koi face miss ho sakta hai. Privacy ke liye poora result check karo."))
        if photo:
            st.image(data)
            if detail == 0:
                st.warning(t("No faces were blurred.", "Koi face blur nahi hua."))
            st.download_button(t("Download photo", "Photo download karo"), data, "blurred_photo.png",
                               "image/png", type="primary", use_container_width=True, on_click="ignore")
        else:
            st.download_button(t("Download video", "Video download karo"), data, "blurred_video.mp4",
                               "video/mp4", type="primary", use_container_width=True, on_click="ignore")
            st.video(data, format="video/mp4")
        return 3, mode
    return 2, mode


def main():
    ui.install_theme()
    ui.header()
    step_slot = st.empty()
    left, right = st.columns([2.15, 1], gap="large")
    with left:
        with st.container(border=True, key="workspace"):
            stage, mode = workspace()
    with right:
        with st.container(border=True, key="help_panel"):
            ui.guide(mode)
        with st.expander(t("Help and app checks", "Help aur app checks")):
            st.caption(t("Files are processed on the hosting server. Avoid sharing private media in bug reports.",
                         "Files hosting server par process hoti hain. Bug report mein private media mat bhejo."))
            st.markdown("[GitHub · Report a bug](https://github.com/ANAYMISHRA1208/face-blur-app/issues/new)")
            if st.button(t("Check app components", "App check karo")):
                try:
                    FaceEngine(recognition=True).detect(np.zeros((320, 320, 3), np.uint8))
                    import imageio_ffmpeg
                    imageio_ffmpeg.get_ffmpeg_exe()
                    st.success(t("Face models and video encoder are ready.", "Face models aur video encoder ready hain."))
                except Exception as exc:
                    st.error(str(exc))
    with step_slot.container():
        ui.steps(stage)


if __name__ == "__main__":
    main()
