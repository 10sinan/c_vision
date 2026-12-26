"""main(): kamera ve --model hatalarında program kapanmamalı (pencere/GL/kamera açmaz).
Çalıştır: python -m unittest tests.test_startup_errors -v"""

import contextlib
import io
import threading
import unittest
from unittest import mock

import main
from cvision.settings import Settings

QUIT_AFTER = 20          # sahte olay kuyruğu bu kadar kare sonra çıkış ister: test takılı kalamaz
SIZE = (1000, 500)
MOUSE = (900, 250)       # sağ kenara yakın: fare modunda göz belirgin biçimde sağda olmalı


class FakeCamera:
    """HeadTracker yerine geçer; TrackerThread gerçektir."""

    def __init__(self, opens=True, good_frames=0):
        self.opens, self.good_frames = opens, good_frames
        self.released = False
        self.failed_read = threading.Event()

    def start_camera(self):
        if not self.opens:
            raise RuntimeError("Kamera (0) açılamadı!")

    def process_frame(self):
        if self.good_frames > 0:
            self.good_frames -= 1
            return True, None, None
        self.failed_read.set()
        return False, None, None

    def release(self):
        self.released = True


class FakeNotice(main.Notice):
    """Gerçek Notice; çizmek yerine o an ekranda olacak metni kaydeder."""
    seen = []

    def draw(self, win_size, now):
        self.seen.append(self.text(now))


class StartupErrorsTest(unittest.TestCase):
    def run_main(self, *argv, camera=None, broken=(), keys=()):
        """:param keys: ilk olarak basılacak tuşlar (3. karede). :return: (renderer, menu, panel satırları, metinler)"""
        renderer = mock.MagicMock(size=SIZE, env=None, model_list=None, model_path=None)

        def load_model(path):
            if path in broken:
                raise ValueError("bozuk dosya")
        renderer.load_model.side_effect = load_model
        menu = mock.MagicMock()
        menu.choose.return_value = main.NO_MODEL
        settings = Settings()
        frames = iter(range(QUIT_AFTER))

        def events():
            i = next(frames, None)
            if i is None:
                return [mock.Mock(type=main.QUIT)]
            if i == 2 and camera is not None and camera.opens:
                camera.failed_read.wait(2)
            if i == 5:
                return [mock.Mock(type=main.KEYDOWN, key=k, mod=0) for k in keys]
            return []

        FakeNotice.seen = []
        pg = main.pygame
        with contextlib.ExitStack() as stack:
            for patch in (
                    mock.patch.object(main.sys, "argv", ["main.py", *argv]),
                    mock.patch.object(main.os.path, "exists", return_value=True),
                    mock.patch.object(main, "Renderer", return_value=renderer),
                    mock.patch.object(main, "Menu", return_value=menu),
                    mock.patch.object(main, "Notice", FakeNotice),
                    mock.patch.object(main, "HeadTracker", return_value=camera),
                    mock.patch.object(main, "find_models", return_value=["a.glb"]),
                    mock.patch.object(main.Settings, "load", return_value=(settings, True)),
                    mock.patch.object(Settings, "save"),           # gerçek settings.json'a yazılmasın
                    mock.patch.object(pg.event, "get", side_effect=events),
                    mock.patch.object(pg.mouse, "get_pos", return_value=MOUSE),
                    mock.patch.object(pg.display, "flip"),
                    mock.patch.object(pg.display, "set_caption"),
                    mock.patch.object(pg, "quit"),
                    contextlib.redirect_stdout(io.StringIO())):
                stack.enter_context(patch)
            panel = stack.enter_context(mock.patch.object(main, "Panel"))
            main.main()
        rows = {r.label: r for r in panel.call_args.args[0]}
        return renderer, menu, rows, [t for t in FakeNotice.seen if t]

    def assert_mouse_mode_until_quit(self, renderer):
        self.assertGreaterEqual(renderer.draw.call_count, QUIT_AFTER)
        self.assertGreater(renderer.draw.call_args.args[0][0], 5.0)    # göz fareyi izliyor (sağda)

    # --- bozuk --model
    def test_broken_model_opens_without_model_and_warns(self):
        renderer, _, _, notices = self.run_main("--mouse", "--model", "bozuk.glb", broken=("bozuk.glb",))
        self.assertEqual([c.args for c in renderer.load_model.call_args_list], [("bozuk.glb",), (None,)])
        self.assertIn("Model yüklenemedi: bozuk.glb", notices[0])
        self.assert_mouse_mode_until_quit(renderer)

    # --- kamera açılamıyor
    def test_camera_cannot_open_continues_with_mouse(self):
        camera = FakeCamera(opens=False)
        renderer, _, _, notices = self.run_main("--model", "a.glb", camera=camera)
        self.assertIn("Kamera açılamadı", notices[0])
        self.assertTrue(camera.released)
        self.assert_mouse_mode_until_quit(renderer)

    def test_camera_cannot_open_hides_calibration_in_menu(self):
        _, menu, _, notices = self.run_main(camera=FakeCamera(opens=False))
        self.assertNotIn(main.CALIBRATION_ITEM, menu.choose.call_args.args[0])
        self.assertIn("Kamera açılamadı", notices[0])

    def test_both_errors_are_shown(self):
        _, _, _, notices = self.run_main("--model", "bozuk.glb", camera=FakeCamera(opens=False),
                                         broken=("bozuk.glb",))
        self.assertIn("Kamera açılamadı", notices[0])
        self.assertIn("bozuk.glb", notices[0])

    # --- kamera kullanım sırasında kopuyor
    def test_camera_lost_continues_with_mouse(self):
        camera = FakeCamera(good_frames=3)
        renderer, _, _, notices = self.run_main("--model", "a.glb", camera=camera)
        self.assertIn("Kameradan görüntü alınamıyor", notices[0])
        self.assertTrue(camera.released)
        self.assert_mouse_mode_until_quit(renderer)

    def test_camera_lost_disables_calibration(self):
        renderer, menu, rows, _ = self.run_main("--model", "a.glb", camera=FakeCamera(good_frames=3),
                                                keys=(main.K_k, main.K_m))
        self.assertNotIn(main.CALIBRATION_ITEM, menu.choose.call_args.args[0])
        self.assertFalse(rows["Mesafe kalibrasyonu"].is_enabled())
        self.assert_mouse_mode_until_quit(renderer)


if __name__ == "__main__":
    unittest.main()
