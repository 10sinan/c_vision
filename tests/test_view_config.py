"""view_config.py için testler (OpenGL gerektirmez). Çalıştır: python -m unittest tests.test_view_config -v"""

import os
import tempfile
import unittest

import contextlib
import io
import json

from cvision.scene.view_config import VIEW_DEFAULTS, parse_view, load_view, save_view

N_KINDS, N_LOOKS = 4, 3


def parse(d):
    return parse_view(d, N_KINDS, N_LOOKS)


class ParseViewTest(unittest.TestCase):
    def test_valid_values_kept(self):
        d = {"model_scale": 1.5, "yaw": -30, "room": False, "fx_kind": 2, "look": 1}
        self.assertEqual(parse(d), {"model_scale": 1.5, "yaw": -30.0, "room": False, "fx_kind": 2, "look": 1})
        self.assertIsInstance(parse(d)["yaw"], float)

    def test_saved_defaults_roundtrip(self):
        self.assertEqual(parse(dict(VIEW_DEFAULTS)), VIEW_DEFAULTS)

    def test_null_ignored(self):
        # eskiden float(None) TypeError ile çöküyordu
        self.assertEqual(parse({"yaw": None, "room": None, "look": None}), {})

    def test_string_bool_rejected(self):
        self.assertEqual(parse({"room": "false", "cover": 0, "effects": 1}), {})

    def test_bool_not_a_number(self):
        self.assertEqual(parse({"yaw": True, "fx_kind": False}), {})

    def test_nan_and_infinity_rejected(self):
        d = {"model_scale": float("nan"), "depth": float("inf"), "pitch": float("-inf"), "look": float("nan")}
        self.assertEqual(parse(d), {})

    def test_numeric_strings_rejected(self):
        self.assertEqual(parse({"yaw": "10", "look": "1"}), {})

    def test_indices_clamped(self):
        self.assertEqual(parse({"fx_kind": 99, "look": -5}), {"fx_kind": N_KINDS - 1, "look": 0})
        self.assertEqual(parse({"fx_kind": 1.9}), {"fx_kind": 1})

    def test_non_dict_and_unknown_keys(self):
        self.assertEqual(parse([1, 2]), {})
        self.assertEqual(parse(None), {})
        self.assertEqual(parse({"foo": 1}), {})


class LoadViewTest(unittest.TestCase):
    def _load(self, text):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.view.json")
            with open(p, "w") as fh:
                fh.write(text)
            return load_view(p, N_KINDS, N_LOOKS)

    def test_missing_and_corrupt(self):
        self.assertEqual(load_view("/nonexistent/m.view.json", N_KINDS, N_LOOKS), {})
        self.assertEqual(self._load("{bozuk"), {})

    def test_json_nan_literal(self):
        self.assertEqual(self._load('{"yaw": NaN, "pitch": Infinity, "depth": 3}'), {"depth": 3.0})


class SaveViewTest(unittest.TestCase):
    def test_writes_and_reads_back(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.view.json")
            self.assertTrue(save_view(p, {"depth": 2.0}))
            with open(p) as fh:
                self.assertEqual(json.load(fh), {"depth": 2.0})

    def test_unwritable_path_warns_instead_of_crashing(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "yok", "m.view.json")   # klasör yok → OSError
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertFalse(save_view(p, {"depth": 2.0}))
            self.assertIn("kaydedilemedi", out.getvalue())


if __name__ == "__main__":
    unittest.main()
