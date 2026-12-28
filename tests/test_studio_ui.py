import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class StudioUITests(unittest.TestCase):
    def test_all_languages_render(self):
        from studio_i18n import LANGUAGES
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=40)
        for language in LANGUAGES:
            app.selectbox(key="ui_language_v2").set_value(language).run(timeout=40)
            self.assertFalse(app.exception, language)

    def test_language_modes_and_recommended_reset(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=40)
        self.assertFalse(app.exception)
        self.assertEqual(app.radio(key="blur_mode_hinglish").value, "Sabko blur karo · Recommended")
        app.selectbox(key="ui_language_v2").set_value("en").run()
        app.radio(key="blur_mode_en").set_value("Keep selected people clear").run()
        self.assertEqual(app.radio(key="blur_mode_en").value, "Keep selected people clear")
        app.radio(key="adv_style_en").set_value("Pixelate").run()
        app.selectbox(key="ui_language_v2").set_value("hi").run()
        self.assertEqual(app.session_state["adv_style_value"], "Pixelate")
        app.selectbox(key="ui_language_v2").set_value("hinglish").run()
        self.assertEqual(app.radio(key="blur_mode_hinglish").value, "Chune hue log clear rakho")
        app.slider(key="adv_strength").set_value(40).run()
        button = next(b for b in app.button if b.label == "Recommended settings wapas lao")
        button.click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.slider(key="adv_strength").value, 90)


if __name__ == "__main__":
    unittest.main()
