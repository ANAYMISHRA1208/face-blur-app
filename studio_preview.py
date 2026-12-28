"""Illustrated, non-personal preview for the blur controls."""
import cv2
import numpy as np
import streamlit as st

from face_core.media import apply_face_effect


@st.cache_data(max_entries=128, show_spinner=False)
def blur_example(style, shape, strength, padding, feather):
    canvas = np.empty((150, 330, 3), dtype=np.uint8)
    for y in range(150):
        canvas[y, :] = (235 - y // 5, 231 - y // 6, 247 - y // 8)
    cv2.ellipse(canvas, (165, 151), (72, 40), 0, 180, 360, (148, 112, 92), -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (165, 63), (31, 39), 0, 0, 360, (154, 105, 72), -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (165, 66), (25, 32), 0, 0, 360, (172, 190, 231), -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (156, 62), (3, 2), 0, 0, 360, (75, 62, 55), -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (174, 62), (3, 2), 0, 0, 360, (75, 62, 55), -1, cv2.LINE_AA)
    cv2.line(canvas, (157, 82), (173, 82), (100, 89, 145), 2, cv2.LINE_AA)
    apply_face_effect(canvas, (139, 35, 52, 65),
                      dict(style=style, shape=shape, strength=strength, padding=padding, feather=feather))
    ok, data = cv2.imencode(".png", canvas)
    if not ok:
        raise RuntimeError("Could not create the example.")
    return data.tobytes()
