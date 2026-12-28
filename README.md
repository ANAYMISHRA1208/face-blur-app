# Face Blur Studio

## Languages and blur appearance

The language menu offers Hinglish, English, and 15 Indian languages. The interface and guidance are stored locally in `studio_translations.json`. User media is never sent to a translation service.

Gaussian blur smooths facial detail, while Pixelate uses square blocks. Shape controls the outline independently, including a square option. The illustrated preview and strength slider are available on the main screen. Edge and video-tracking adjustments remain in Advanced settings.

Translations were prepared with machine assistance and edited for key controls and instructions. Native-speaker review is still recommended, especially for less commonly used terminology. Run the localization tests after changing UI text to catch missing translations.

Blur faces in photos and videos using a simple Streamlit interface. Upload a file, choose who to blur, and download the result. Optional advanced settings control face search, appearance and video coverage.

## Quick start on Windows

1. Install 64-bit Python 3.11–3.13 with the Python Launcher.
2. Extract the entire project folder.
3. Double-click run.bat. The first run installs dependencies and needs internet access.
4. Open the local URL shown in the terminal if the browser does not open automatically.

Press Ctrl+C in the terminal to stop the app.

## Manual start

From the project folder in PowerShell

    py -3.13 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m streamlit run app.py

Use your installed supported Python version if 3.13 is unavailable. On macOS or Linux, use python3 and the virtual environment's bin/python.

## Using the app

* Everyone blurs all detected faces in a video. Photos blur all detected faces.
* Choose who to blur searches the video and lets you select people by their thumbnails.
* Keep selected people clear blurs other and uncertain faces. Matching can still make mistakes.
* Merge duplicate people if different views of one person appear as separate entries.
* In Advanced settings, higher scan density checks more moments. Lower confidence finds more possible faces. Lower grouping strictness combines similar faces more readily. Use Update groups to regroup cached observations.
* Style, shape, strength, padding and soft edges change the appearance. Video coverage settings extend masks around detections and fill short gaps.

Video rendering examines every frame and fills short detection gaps. Review the entire exported video before sharing. Detection can miss faces, especially with occlusion, fast motion, profile views or poor lighting. The Everyone mode is preferable when everyone should be blurred. Processing time depends on video size and server speed. The app runs on CPU on Streamlit Cloud. Uploaded files are processed on the hosting server. Video is re-encoded at a constant frame rate, so variable-frame-rate timing may differ.

## Models and dependencies

YuNet detects faces and SFace compares face features. Model licenses are in models/LICENSE-YuNet.txt and models/LICENSE-SFace.txt. Missing model files are downloaded on first use and checked against SHA-256 hashes. See https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet and https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface.

OpenCV handles frame processing. imageio-ffmpeg supplies FFmpeg for H.264/AAC export and preserves the first audio track when available. Streamlit Cloud can run app.py with requirements.txt and packages.txt.

## Tests

    .\.venv\Scripts\python.exe -m unittest discover -s tests -v
