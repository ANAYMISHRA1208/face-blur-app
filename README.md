# Face Blur Studio

A local Streamlit app for blurring faces in photos and videos. Automatic mode blurs every detected face. Selective mode scans a video, shows face thumbnails and blurs only the people you select. Video exports use H.264 and retain the first audio track when available.

## Windows quick start

1. Install 64-bit Python 3.11–3.13 if it is not already installed. Include the Python Launcher.
2. Extract the entire project folder.
3. Double-click run.bat. The first run creates a virtual environment and installs dependencies. Internet access is needed for installation.
4. Open the local URL shown in the terminal if the browser does not open automatically.

To stop the app, press Ctrl+C in the terminal.

## Manual start

From the project folder in PowerShell

    py -3.13 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m streamlit run app.py

Use your installed supported Python version if 3.13 is unavailable. On macOS or Linux, create a virtual environment with python3, then use its bin/python to install requirements and run Streamlit.

## Using selective blur

Upload a video and scan it. Lower the frame interval to catch brief appearances. Higher matching thresholds are stricter and can split one person into multiple entries. Lower thresholds can merge different people. Select the thumbnails to blur, then export. Scan again after changing scan settings.

Detection and matching can miss faces or confuse people, especially with occlusion, profile views, fast motion or poor lighting. Review the entire output before sharing. Automatic mode is preferable when everyone should be blurred. Processing time depends on video length and computer speed. Video is re-encoded at a constant frame rate, so variable-frame-rate timing may differ.

## Models and dependencies

The models are YuNet (face detection) and SFace (face features) from OpenCV Zoo. Model licenses are in models/LICENSE-YuNet.txt and models/LICENSE-SFace.txt. Missing model files are downloaded on first use and checked against SHA-256 hashes. See https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet and https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface.

OpenCV handles frame processing. imageio-ffmpeg supplies FFmpeg for H.264/AAC export. Streamlit Cloud can run app.py with requirements.txt and packages.txt.

## Tests

After installing requirements, run

    .\.venv\Scripts\python.exe -m unittest discover -s tests -v
