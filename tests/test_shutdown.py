"""main.shutdown için testler (pencere/GL açmaz). Çalıştır: python -m unittest tests.test_shutdown -v"""

import unittest
from unittest import mock

import main


class Fake:
    def __init__(self, log, name, fail=None, active=False):
        self.log, self.name, self.fail, self.active = log, name, fail, active

    def _call(self, what):
        self.log.append(f"{self.name}.{what}")
        if self.fail == what:
            raise OSError(f"{self.name}.{what} başarısız")

    def stop(self): self._call("stop")
    def save_view(self): self._call("save_view")
    def save(self): self._call("save")


class ShutdownTest(unittest.TestCase):
    def run_shutdown(self, fail_on=None, tracker=True):
        log = []
        rec = Fake(log, "recorder", fail_on.get("recorder") if fail_on else None, active=True)
        ren = Fake(log, "renderer", fail_on.get("renderer") if fail_on else None)
        st = Fake(log, "settings", fail_on.get("settings") if fail_on else None)
        trk = Fake(log, "tracker") if tracker else None
        with mock.patch.object(main.pygame, "quit", lambda: log.append("pygame.quit")):
            try:
                main.shutdown(rec, ren, st, 2.0, trk)
            except OSError:
                log.append("raised")
        return log, st

    def test_order_preserved(self):
        log, st = self.run_shutdown()
        self.assertEqual(log, ["recorder.stop", "renderer.save_view", "settings.save",
                               "tracker.stop", "pygame.quit"])
        self.assertEqual(st.parallax_gain, 2.0)

    def test_tracker_stops_when_settings_save_fails(self):
        log, _ = self.run_shutdown({"settings": "save"})
        self.assertEqual(log[-3:], ["tracker.stop", "pygame.quit", "raised"])

    def test_tracker_stops_when_recorder_fails(self):
        log, _ = self.run_shutdown({"recorder": "stop"})
        self.assertEqual(log, ["recorder.stop", "tracker.stop", "pygame.quit", "raised"])

    def test_no_tracker_in_mouse_mode(self):
        log, _ = self.run_shutdown(tracker=False)
        self.assertEqual(log[-1], "pygame.quit")
        self.assertNotIn("tracker.stop", log)


if __name__ == "__main__":
    unittest.main()
