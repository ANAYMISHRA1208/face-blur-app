import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class StudioUITests(unittest.TestCase):
    def test_language_modes_and_recommended_reset(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py")).run(timeout=40)
        self.assertFalse(app.exception)
        self.assertEqual(app.radio(key="blur_mode_Hinglish").value, "Sabko blur karo · Recommended")
        app.selectbox(key="ui_language").select("English").run()
        app.radio(key="blur_mode_English").set_value("Keep selected people clear").run()
        self.assertEqual(app.radio(key="blur_mode_English").value, "Keep selected people clear")
        app.selectbox(key="ui_language").select("Hinglish").run()
        self.assertEqual(app.radio(key="blur_mode_Hinglish").value, "Chune hue log clear rakho")
        app.slider(key="adv_strength").set_value(40).run()
        button = next(b for b in app.button if b.label == "Recommended settings wapas lao")
        button.click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.slider(key="adv_strength").value, 90)


if __name__ == "__main__":
    unittest.main()
