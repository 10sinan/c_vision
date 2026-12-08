"""head_tracker.py model indirme yardımcıları için testler (kamera/ağ gerektirmez).
Çalıştır: python -m unittest test_head_tracker -v"""

import hashlib
import os
import pathlib
import tempfile
import unittest

import head_tracker as H


class ModelDownloadTest(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.d = self._dir.name
        self.src = os.path.join(self.d, "kaynak.task")
        self.data = b"model-baytlari" * 1000
        with open(self.src, "wb") as fh:
            fh.write(self.data)
        self.sha = hashlib.sha256(self.data).hexdigest()
        self.url = pathlib.Path(self.src).as_uri()   # file:// -> ağsız indirme
        self.dst = os.path.join(self.d, "face_landmarker.task")

    def tearDown(self):
        self._dir.cleanup()

    def test_repo_model_matches_pinned_hash(self):
        path = os.path.join(os.path.dirname(os.path.abspath(H.__file__)), "face_landmarker.task")
        if not os.path.exists(path):
            self.skipTest("face_landmarker.task yok")
        self.assertEqual(H.file_sha256(path), H.MODEL_SHA256)

    def test_good_download_installed(self):
        H.download_model(self.dst, url=self.url, expected_sha256=self.sha)
        with open(self.dst, "rb") as fh:
            self.assertEqual(fh.read(), self.data)
        self.assertFalse(os.path.exists(self.dst + ".part"))

    def test_bad_hash_leaves_nothing(self):
        with self.assertRaises(RuntimeError):
            H.download_model(self.dst, url=self.url, expected_sha256="0" * 64)
        self.assertFalse(os.path.exists(self.dst))
        self.assertFalse(os.path.exists(self.dst + ".part"))

    def test_failed_download_leaves_nothing(self):
        with self.assertRaises(OSError):
            H.download_model(self.dst, url=pathlib.Path(self.d, "yok.task").as_uri(), expected_sha256=self.sha)
        self.assertFalse(os.path.exists(self.dst))
        self.assertFalse(os.path.exists(self.dst + ".part"))


if __name__ == "__main__":
    unittest.main()
