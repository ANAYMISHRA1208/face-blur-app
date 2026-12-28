import ast
import unittest
from pathlib import Path

import numpy as np

from face_core.media import apply_face_effect
from studio_i18n import LANGUAGES, TRANSLATIONS, translate
from studio_preview import blur_example

ROOT = Path(__file__).resolve().parents[1]


def literals(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.IfExp):
        return literals(node.body) + literals(node.orelse)
    return []


class LocalizationTests(unittest.TestCase):
    def test_every_language_covers_all_ui_messages(self):
        messages = set()
        for name in ("app.py", "studio_ui.py"):
            tree = ast.parse((ROOT / name).read_text(encoding="utf-8-sig"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "t" and node.args:
                    messages.update(literals(node.args[0]))
        self.assertEqual(set(TRANSLATIONS), set(LANGUAGES) - {"en", "hinglish"})
        for language, translations in TRANSLATIONS.items():
            self.assertEqual(set(translations), messages, language)
            self.assertTrue(all(value.strip() for value in translations.values()), language)
            self.assertNotEqual(translate("Blur strength", None, language), "Blur strength")

    def test_square_covers_a_square_around_a_tall_face(self):
        original = np.random.default_rng(4).integers(0, 256, (100, 100, 3), dtype=np.uint8)
        square, rectangle = original.copy(), original.copy()
        options = dict(style="Gaussian blur", strength=90, padding=0, feather=0)
        apply_face_effect(square, (40, 30, 20, 40), dict(options, shape="Square"))
        apply_face_effect(rectangle, (40, 30, 20, 40), dict(options, shape="Rectangle"))
        self.assertFalse(np.array_equal(square[40:60, 31:39], original[40:60, 31:39]))
        np.testing.assert_array_equal(rectangle[40:60, 31:39], original[40:60, 31:39])

    def test_illustrated_examples_change_with_style(self):
        a = blur_example("Gaussian blur", "Rounded", 90, .25, .1)
        b = blur_example("Pixelate", "Square", 90, .25, .1)
        self.assertNotEqual(a, b)


if __name__ == "__main__":
    unittest.main()
