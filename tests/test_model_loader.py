"""model_loader uzantı kontrolü için testler (sürükle-bırak). Çalıştır: python -m unittest tests.test_model_loader -v"""

import unittest

from cvision.scene import model_loader as ML


class SupportedModelTest(unittest.TestCase):
    def test_supported_extensions(self):
        for p in ("a.glb", "/home/x/Downloads/b.gltf", "c.obj", "D.GLB", "e.Obj", "klasör adı/ağaç.gltf"):
            self.assertTrue(ML.is_supported_model(p), p)

    def test_unsupported(self):
        for p in ("a.fbx", "b.stl", "c.png", "glb", "noext", "a.glb.txt", "/tmp/model.glb/", ""):
            self.assertFalse(ML.is_supported_model(p), p)

    def test_message_names_file_and_formats(self):
        msg = ML.unsupported_message("/home/x/Downloads/araba.fbx")
        self.assertIn("araba.fbx", msg)
        self.assertNotIn("Downloads", msg)   # tam yol değil, yalnızca dosya adı
        for ext in ML.MODEL_EXTENSIONS:
            self.assertIn(ext, msg)


if __name__ == "__main__":
    unittest.main()
