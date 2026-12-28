"""Presentation and beginner guidance for Face Blur Studio."""
import base64
from html import escape
from pathlib import Path

import streamlit as st
from studio_i18n import LANGUAGES, LANGUAGE_LABELS, translate
from studio_preview import blur_example

ROOT = Path(__file__).resolve().parent


def language_code():
    return st.session_state.get("ui_language_v2", "hinglish")


def t(english, hinglish=None):
    return translate(english, hinglish, language_code())


def install_theme():
    art = base64.b64encode((ROOT / "studio_art.svg").read_bytes()).decode("ascii")
    css = (ROOT / "studio_theme.css").read_text(encoding="utf-8")
    def icon_url(paths, color):
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
               f'stroke="{color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{paths}</svg>')
        return base64.b64encode(svg.encode()).decode("ascii")
    logo = icon_url('<path d="M8 3H4v5m12-5h4v5M4 16v5h4m12-5v5h-4M7 12c3-5 7-5 10 0-3 5-7 5-10 0Z"/><circle cx="12" cy="12" r="2"/>', "#ffffff")
    icons = f".studio-logo::before {{background-image:url(data:image/svg+xml;base64,{logo});}}"
    for name, paths in ICON_PATHS.items():
        data = icon_url(paths, "#6246d6")
        icons += f".icon-{name}::before {{background-image:url(data:image/svg+xml;base64,{data});}}"
    rtl = """
      [data-testid="stMarkdownContainer"] p, [data-testid="stCaptionContainer"] p {
        direction: rtl; text-align: right; unicode-bidi: plaintext;
      }
    """ if language_code() == "ur" else ""
    st.html(f"<style>{css}\n.studio-hero-art {{background-image: url(data:image/svg+xml;base64,{art});}}\n{icons}\n{rtl}</style>")


def header():
    brand, language = st.columns([3.7, 1.6], vertical_alignment="center")
    with brand:
        st.html(f'''<div class="studio-brand">
          <div class="studio-logo" aria-hidden="true"></div>
          <div><div class="studio-brand-name">Face Blur Studio</div><div class="studio-brand-sub">{escape(t("Media workspace", "Media workspace"))}</div></div>
        </div>''')
    with language:
        st.selectbox("🌐 " + LANGUAGE_LABELS[language_code()], list(LANGUAGES), format_func=LANGUAGES.get,
                     key="ui_language_v2")
    title = t("Face blurring made simple.", "Face blur, ab bilkul aasaan.")
    description = t("Upload your media, choose who to blur, and download your result.",
                    "Photo ya video upload karo, kiska face blur karna hai chuno, aur result download karo.")
    badge = t("Photo & video studio", "Photo aur video studio")
    st.html(f'''<section class="studio-hero" dir="auto">
      <div class="studio-hero-art" aria-hidden="true"></div>
      <div class="studio-hero-copy" dir="auto"><div class="studio-eyebrow">{escape(badge)}</div>
      <h1>{escape(title)}</h1><p>{escape(description)}</p></div></section>''')


def steps(stage):
    labels = [t("Upload", "Upload karo"), t("Choose blur", "Blur chuno"), t("Download", "Download karo")]
    items = []
    for i, label in enumerate(labels, 1):
        state = "active" if i == stage else "done" if i < stage else ""
        number = "✓" if i < stage else str(i)
        items.append(f'<div class="studio-step {state}"><span>{number}</span><b>{escape(label)}</b></div>')
    st.html('<div class="studio-steps">' + "".join(items) + "</div>")


def heading(number, title, description):
    st.html(f'''<div class="studio-heading" dir="auto"><div class="studio-number">{number}</div>
      <div><h2>{escape(title)}</h2><p>{escape(description)}</p></div></div>''')


MODES = ("all", "choose", "keep")


def mode_labels():
    return {
        "all": t("Blur everyone · Recommended", "Sabko blur karo · Recommended"),
        "choose": t("Choose who to blur", "Kise blur karna hai chuno"),
        "keep": t("Keep selected people clear", "Chune hue log clear rakho"),
    }


def mode_descriptions():
    return {
        "all": t("Hide every detected face. The easiest place to start.",
                 "Jo faces milenge sab blur honge. Shuru karne ka sabse aasaan tareeka."),
        "choose": t("Pick faces from previews. Other faces may remain visible.",
                    "Photo dekhkar faces chuno. Baaki faces dikh sakte hain."),
        "keep": t("Pick who stays visible. Other and uncertain faces are blurred.",
                  "Jinhe clear rakhna hai unhe chuno. Baaki aur unclear matches blur honge."),
    }


def mode_picker():
    labels, descriptions = mode_labels(), mode_descriptions()
    language = language_code()
    options = [labels[m] for m in MODES]
    current = st.session_state.get("last_mode", "all")
    with st.container(key="mode_choices"):
        choice = st.radio("Blur mode", options, index=MODES.index(current), label_visibility="collapsed", width="stretch",
                          captions=[descriptions[m] for m in MODES], key=f"blur_mode_{language}")
    mode = MODES[options.index(choice)]
    st.session_state.last_mode = mode
    return mode


ICON_PATHS = {
    "upload": '<path d="M12 16V4m-5 5 5-5 5 5M4 16v4h16v-4"/>',
    "choose": '<circle cx="9" cy="8" r="3"/><path d="M3 20v-2a6 6 0 0 1 12 0v2m2-12 2 2 3-4"/>',
    "save": '<path d="M12 3v12m-5-5 5 5 5-5M4 17v4h16v-4"/>',
}


def guide(mode):
    entries = [
        ("upload", t("Add your file", "File add karo"),
         t("Use the upload box for a photo or video up to 200 MB.",
           "Upload box se 200 MB tak ki photo ya video chuno.")),
        ("choose", t("Choose a mode", "Mode chuno"),
         t("Start with Blur everyone. Pick a person only when needed.",
           "Pehle Sabko blur try karo. Kisi khaas ko chunna ho tab doosra mode lo.")),
        ("save", t("Review and save", "Check karke save karo"),
         t("Watch the result, then download it to your device.",
           "Result dekh lo, phir apne device par download karo.")),
    ]
    rows = []
    for icon, label, description in entries:
        rows.append(f'''<div class="studio-guide-row"><div class="studio-guide-icon icon-{icon}" aria-hidden="true"></div>
          <div><b>{escape(label)}</b><p>{escape(description)}</p></div></div>''')
    title = t("Quick guide", "Chhoti si guide")
    sub = t("Your first blur in three steps.", "Teen steps mein pehla blur banao.")
    tiptitle = t("Current mode", "Abhi ka mode")
    tip = mode_descriptions()[mode]
    st.html(f'''<div dir="auto"><div class="studio-small-label">{escape(t("Studio guide", "Studio guide"))}</div>
      <div class="studio-guide-title">{escape(title)}</div><div class="studio-guide-sub">{escape(sub)}</div>
      {''.join(rows)}<div class="studio-tip"><b>{escape(tiptitle)}</b>{escape(tip)}</div></div>''')


def reset_advanced():
    for key in list(st.session_state):
        if key.startswith("adv_"):
            del st.session_state[key]


def note(text):
    st.caption(text)


def localized_choice(label, values, labels, key, radio=False, horizontal=False):
    saved_key = key + "_value"
    current = st.session_state.get(saved_key, values[0])
    index = values.index(current) if current in values else 0
    widget_key = key + "_" + language_code()
    if radio:
        selected = st.radio(label, labels, index=index, key=widget_key,
                            horizontal=horizontal, width="stretch")
    else:
        selected = st.selectbox(label, labels, index=index, key=widget_key)
    value = values[labels.index(selected)]
    st.session_state[saved_key] = value
    return value


def appearance_panel():
    st.markdown("#### " + t("Blur look", "Blur ka look"))
    note(t("Choose how the face should be covered. The example updates as you change settings.",
           "Face kaise cover ho chuno. Settings badalne par example bhi badlega."))
    style = localized_choice(
        t("Blur style", "Blur style"), ["Gaussian blur", "Pixelate"],
        [t("Gaussian blur", "Gaussian blur"), t("Pixelate", "Pixelate")], "adv_style", radio=True, horizontal=True)
    if style == "Gaussian blur":
        note(t("Gaussian blur softly blends details together.",
               "Gaussian blur mein chehre ki details dhundhli ho jaati hain."))
    else:
        note(t("Pixelate replaces details with visible square blocks.",
               "Pixelate mein details ki jagah chaukor blocks dikhte hain."))
    shape = localized_choice(
        t("Blur shape", "Blur ki shape"), ["Rounded", "Square", "Rectangle", "Oval"],
        [t("Rounded corners", "Gol kone"), t("Square", "Chaukor square"),
         t("Rectangle", "Rectangle"), t("Oval", "Andakar")], "adv_shape")
    note(t("Shape controls the outline around the face. Rounded corners work well for most faces.",
           "Shape se face ke aas-paas ki boundary badalti hai. Aksar gol kone theek rehte hain."))
    strength = st.slider(t("Blur strength", "Blur kitna strong ho"), 20, 100, 90, key="adv_strength")
    note(t("Lower shows more detail. Higher hides more detail. Review the result before sharing.",
           "Kam par zyada details dikhenge. Zyada par kam details dikhenge. Share karne se pehle result check karo."))
    padding = st.session_state.get("adv_padding", 25) / 100
    feather = st.session_state.get("adv_feather", 10) / 100
    st.image(blur_example(style, shape, strength, padding, feather), width=330,
             caption=t("Illustrated preview", "Example mein blur ka look"))
    return dict(style=style, shape=shape, strength=strength)


def advanced(photo=False):
    with st.expander(t("Advanced settings · optional", "Advanced settings · optional")):
        note(t("Recommended defaults are ready. Open a tab only if you want to fine-tune.",
               "Recommended settings pehle se lagi hain. Badalna ho tabhi neeche ke tabs kholo."))
        search, edges, coverage = st.tabs([
            t("Face search", "Face dhoondhna"), t("Blur edges", "Blur ke kinare"),
            t("Video coverage", "Video coverage")])
        with search:
            density = st.slider(t("Scan density · checks per second", "Scan density · ek second mein checks"),
                                0.5, 5.0, 3.0, 0.5, key="adv_density", disabled=photo)
            note(t("Lower is faster. Higher checks more moments and can catch brief appearances.",
                   "Kam par scan tez. Zyada par aur moments check honge, chhota appearance bhi mil sakta hai."))
            confidence = st.slider(t("Minimum face confidence", "Face par minimum yakeen"),
                                   0.55, 0.90, 0.65, 0.01, key="adv_confidence")
            note(t("Lower finds more possible faces, including false ones. Higher is stricter and may miss faces.",
                   "Kam par zyada possible faces milte hain, galat bhi ho sakte hain. Zyada par asli face bhi miss ho sakta hai."))
            threshold = st.slider(t("Grouping strictness", "Ek insaan ko group karne ki sakhti"),
                                  0.30, 0.65, 0.45, 0.01, key="adv_threshold", disabled=photo)
            note(t("Lower combines similar angles more easily. Higher may split one person into several entries.",
                   "Kam par ek face ke alag angles saath aa sakte hain. Zyada par ek hi insaan ki multiple entries ban sakti hain."))
        with edges:
            padding = st.slider(t("Extra space around face (%)", "Face ke bahar extra jagah (%)"),
                                0, 60, 25, key="adv_padding")
            note(t("Higher covers more around the face, including nearby edges.",
                   "Zyada par face ke aas-paas ka hissa bhi blur hoga."))
            feather = st.slider(t("Soft edge (%)", "Blur ke kinare kitne soft (%)"), 0, 50, 10, key="adv_feather")
            note(t("Higher makes the outer edge softer. Zero gives a crisp edge.",
                   "Zyada par bahar ka kinaara soft. Zero par saaf boundary dikhegi."))
        with coverage:
            hold = st.slider(t("Extra coverage before and after (seconds)", "Face milne se pehle aur baad coverage (seconds)"),
                             0.5, 1.0, 0.5, 0.1, key="adv_hold", disabled=photo)
            note(t("Higher keeps the blur on longer near the start and end of a face track.",
                   "Zyada par face track ke shuru aur end mein blur aur der rahega."))
            gap = st.slider(t("Fill short gaps up to (seconds)", "Beech ka gap bharo, maximum seconds"),
                            1.25, 2.0, 1.25, 0.25, key="adv_gap", disabled=photo)
            note(t("Higher fills longer missed detections. It can cover extra areas during movement.",
                   "Zyada par detection miss hone ka lamba gap bharega. Movement mein extra jagah bhi cover ho sakti hai."))
        st.button(t("Reset to recommended", "Recommended settings wapas lao"), on_click=reset_advanced)
    return ((density, confidence), threshold, dict(padding=padding / 100, feather=feather / 100),
            dict(padding_seconds=hold, max_gap_seconds=gap))
