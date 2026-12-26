"""model_loader önbelleği için testler (OpenGL ve trimesh gerektirmez). Çalıştır: python -m unittest tests.test_model_cache -v"""

import os
import tempfile
import unittest

import numpy as np
from PIL import Image

from cvision.scene import model_loader as ML


def _part(nv, nf, seed, image=None, uv=False, vcolors=False):
    rng = np.random.default_rng(seed)
    return {
        "vertices": rng.random((nv, 3), dtype=np.float32),
        "normals": rng.random((nv, 3), dtype=np.float32),
        "faces": rng.integers(0, nv, (nf, 3)).astype(np.uint32),
        "uv": rng.random((nv, 2), dtype=np.float32) if uv else None,
        "image": image,
        "vcolors": rng.random((nv, 4), dtype=np.float32) if vcolors else None,
        "color": rng.random(4, dtype=np.float32),
    }


def _sample_parts():
    shared = Image.fromarray(np.random.default_rng(1).integers(0, 255, (8, 16, 4), dtype=np.uint8))
    rgb = Image.fromarray(np.random.default_rng(2).integers(0, 255, (4, 4, 3), dtype=np.uint8))
    return [
        _part(5, 3, 10, shared, uv=True),
        _part(7, 4, 11),                       # dokusuz, düz renk
        _part(4, 2, 12, shared, uv=True),      # aynı dokuyu paylaşır
        _part(6, 5, 13, vcolors=True),         # köşe renkli
        _part(3, 1, 14, rgb, uv=True),         # RGB doku -> RGBA saklanır
    ]


class RoundTripTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "m.npz")

    def tearDown(self):
        self.dir.cleanup()

    def test_parts_survive_save_and_load(self):
        parts = _sample_parts()
        ML.save_parts(parts, self.path)
        back = ML.load_parts(self.path)
        self.assertEqual(len(back), len(parts))
        for a, b in zip(parts, back):
            for key in ("vertices", "normals", "faces", "color"):
                self.assertTrue(np.array_equal(a[key], b[key]), key)
                self.assertEqual(b[key].dtype, a[key].dtype)
            for key in ("uv", "vcolors"):
                self.assertEqual(a[key] is None, b[key] is None, key)
                if a[key] is not None:
                    self.assertTrue(np.array_equal(a[key], b[key]), key)
            self.assertEqual(a["image"] is None, b["image"] is None)
            if a["image"] is not None:
                self.assertEqual(b["image"].mode, "RGBA")
                self.assertTrue(np.array_equal(np.asarray(a["image"].convert("RGBA")), np.asarray(b["image"])))

    def test_shared_texture_stays_shared(self):
        """Renderer dokuları nesne kimliğiyle tekilleştirir: paylaşılan doku tek nesne olarak dönmeli."""
        ML.save_parts(_sample_parts(), self.path)
        back = ML.load_parts(self.path)
        self.assertIs(back[0]["image"], back[2]["image"])
        self.assertIsNot(back[0]["image"], back[4]["image"])

    def test_no_temp_files_left_behind(self):
        ML.save_parts(_sample_parts(), self.path)
        self.assertEqual(os.listdir(self.dir.name), ["m.npz"])


class CachedLoadTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.cache = os.path.join(self.dir.name, "cache")
        self.model = os.path.join(self.dir.name, "sahne.glb")
        with open(self.model, "wb") as fh:
            fh.write(b"glb")
        self.calls = 0
        self._orig = ML.load_gltf

        def fake_load_gltf(path):
            self.calls += 1
            return _sample_parts()
        ML.load_gltf = fake_load_gltf

    def tearDown(self):
        ML.load_gltf = self._orig
        self.dir.cleanup()

    def test_second_load_comes_from_cache(self):
        first = ML.load_model(self.model, self.cache)
        second = ML.load_model(self.model, self.cache)
        self.assertEqual(self.calls, 1)
        self.assertTrue(np.array_equal(first[0]["vertices"], second[0]["vertices"]))

    def test_changed_model_reloads_and_old_cache_is_removed(self):
        ML.load_model(self.model, self.cache)
        old = ML.cache_path(self.model, self.cache)
        with open(self.model, "wb") as fh:
            fh.write(b"glb, daha uzun")              # boyut değişti -> yeni anahtar
        ML.load_model(self.model, self.cache)
        self.assertEqual(self.calls, 2)
        self.assertEqual(os.listdir(self.cache), [os.path.basename(ML.cache_path(self.model, self.cache))])
        self.assertNotEqual(old, ML.cache_path(self.model, self.cache))

    def test_other_models_cache_is_kept(self):
        other = os.path.join(self.cache, "sahne_iki-1-1-v1.npz")   # adı "sahne" ile başlayan başka model
        os.makedirs(self.cache)
        open(other, "wb").close()
        ML.load_model(self.model, self.cache)
        self.assertTrue(os.path.exists(other))

    def test_corrupt_cache_falls_back_to_full_load(self):
        os.makedirs(self.cache)
        with open(ML.cache_path(self.model, self.cache), "wb") as fh:
            fh.write(b"PK\x03\x04 bozuk")
        parts = ML.load_model(self.model, self.cache)
        self.assertEqual(self.calls, 1)
        self.assertEqual(len(parts), len(_sample_parts()))
        ML.load_model(self.model, self.cache)        # bozuk dosyanın yerine sağlamı yazıldı
        self.assertEqual(self.calls, 1)

    def test_no_cache_dir_disables_cache(self):
        ML.load_model(self.model, None)
        ML.load_model(self.model, None)
        self.assertEqual(self.calls, 2)
        self.assertFalse(os.path.exists(self.cache))


if __name__ == "__main__":
    unittest.main()
