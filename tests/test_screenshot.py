"""screenshot.py için testler (OpenGL gerektirmez). Çalıştır: python -m unittest tests.test_screenshot -v"""

import os
import tempfile
import unittest
from datetime import datetime

import cv2
import numpy as np

from cvision.output import screenshot as S

WHEN = datetime(2026, 12, 8, 14, 30, 5)


class ScreenshotTest(unittest.TestCase):
    def test_path_name(self):
        self.assertEqual(S.screenshot_path("/d", WHEN, exists=lambda p: False), "/d/ekran_20261208_143005.png")

    def test_path_avoids_overwrite(self):
        taken = {"/d/ekran_20261208_143005.png", "/d/ekran_20261208_143005_2.png"}
        self.assertEqual(S.screenshot_path("/d", WHEN, exists=taken.__contains__), "/d/ekran_20261208_143005_3.png")

    def test_default_dir_is_not_recordings(self):
        self.assertEqual(os.path.basename(S.SCREENSHOTS_DIR), "goruntuler")

    def test_save_writes_rgb_png_in_private_dir(self):
        rgb = np.zeros((20, 30, 3), dtype=np.uint8)
        rgb[:] = (255, 0, 0)   # kırmızı
        with tempfile.TemporaryDirectory() as d:
            sub = os.path.join(d, "goruntuler")
            p1 = S.save_screenshot(rgb, sub, WHEN)
            p2 = S.save_screenshot(rgb, sub, WHEN)
            self.assertNotEqual(p1, p2)
            self.assertEqual(os.stat(sub).st_mode & 0o777, 0o700)
            img = cv2.imread(p1)   # BGR
            self.assertEqual(img.shape, (20, 30, 3))
            self.assertEqual(tuple(img[0, 0]), (0, 0, 255))

    def test_existing_directory_is_made_private(self):
        with tempfile.TemporaryDirectory() as d:
            sub = os.path.join(d, "goruntuler")
            os.mkdir(sub, 0o755)
            os.chmod(sub, 0o755)
            S.save_screenshot(np.zeros((4, 4, 3), dtype=np.uint8), sub, WHEN)
            self.assertEqual(os.stat(sub).st_mode & 0o777, 0o700)

    def test_unwritable_directory_raises_oserror(self):
        # main.py OSError'ı yakalayıp ekranda uyarı gösteriyor
        with tempfile.TemporaryDirectory() as d:
            blocker = os.path.join(d, "dosya")
            open(blocker, "w").close()
            with self.assertRaises(OSError):
                S.save_screenshot(np.zeros((4, 4, 3), dtype=np.uint8), os.path.join(blocker, "g"), WHEN)


if __name__ == "__main__":
    unittest.main()
