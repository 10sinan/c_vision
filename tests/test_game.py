"""game.py testleri (OpenGL ve kamera gerekmez)."""
import unittest

from cvision.game import (FireflyGame, SPOTS, STORY, HOLD_S, START_LIGHT, GAME_VIEW, is_game_model, story_end)
from cvision.scene.view_config import VIEW_DEFAULTS


def catch(game, dt=1 / 60):
    """Hedefi yakalanana kadar görünür tutar. :return: update'in döndürdüğü cümle"""
    for _ in range(1000):
        text = game.update(dt, True, True)
        if text:
            return text
    raise AssertionError("yakalanmadı")


class TestFireflyGame(unittest.TestCase):
    def test_hidden_target_is_never_caught(self):
        g = FireflyGame()
        for _ in range(600):
            self.assertIsNone(g.update(1 / 60, False, True))
        self.assertEqual(g.found, 0)

    def test_needs_full_hold_time(self):
        g = FireflyGame()
        g.update(0.05, True, True)
        t = 0.05
        while t < HOLD_S - 0.06:
            self.assertIsNone(g.update(0.05, True, True))
            t += 0.05
        self.assertEqual(g.found, 0)
        catch(g)
        self.assertEqual(g.found, 1)

    def test_flicker_slows_but_does_not_reset(self):
        g = FireflyGame()
        for _ in range(5):
            g.update(0.1, True, True)
        before = g.hold
        g.update(0.1, False, True)
        self.assertLess(g.hold, before)
        self.assertGreater(g.hold, 0.0)

    def test_long_frame_cannot_catch_at_once(self):
        g = FireflyGame()
        self.assertIsNone(g.update(30.0, True, True))
        self.assertEqual(g.found, 0)
        self.assertLess(g.elapsed, 1.0)

    def test_lost_face_pauses_hold_and_clock(self):
        g = FireflyGame()
        g.update(0.1, True, True)
        hold, elapsed = g.hold, g.elapsed
        for _ in range(100):
            self.assertIsNone(g.update(0.1, True, False))
        self.assertEqual((g.hold, g.elapsed), (hold, elapsed))

    def test_full_game_tells_story_in_order_and_stops(self):
        g = FireflyGame()
        texts = [catch(g) for _ in SPOTS]
        self.assertEqual(texts[:-1], list(STORY[1:]))
        self.assertEqual(texts[-1], story_end(g.elapsed))
        self.assertTrue(g.done)
        self.assertIsNone(g.marker(0.0))
        elapsed = g.elapsed
        self.assertIsNone(g.update(0.1, True, True))
        self.assertEqual(g.elapsed, elapsed)

    def test_light_grows_to_full(self):
        g = FireflyGame()
        self.assertAlmostEqual(g.light, START_LIGHT)
        last = g.light
        for _ in SPOTS:
            catch(g)
            for _ in range(300):
                g.update(1 / 60, False, True)
            self.assertGreater(g.light, last)
            last = g.light
        self.assertAlmostEqual(g.light, 1.0, places=2)

    def test_hint_grows_toward_right_angle(self):
        g = FireflyGame()
        x = SPOTS[0][1]
        hints = [g.marker(x * k)[1] for k in (-1.0, 0.0, 0.5, 1.0, 1.5)]
        self.assertEqual(hints[0], hints[1])
        self.assertGreater(hints[1], 0.0)
        self.assertLess(hints[1], hints[2])
        self.assertLess(hints[2], hints[3])
        self.assertEqual(hints[3], 1.0)
        self.assertEqual(hints[4], 1.0)      # doğru açının ötesinde de tam güç


class TestGameData(unittest.TestCase):
    def test_spots_alternate_sides(self):
        # Art arda aynı yan olursa tek eğilmede birden çok böcek yakalanır
        sides = [x > 0 for _, x in SPOTS]
        self.assertTrue(all(a != b for a, b in zip(sides, sides[1:])))
        self.assertEqual(len(STORY), len(SPOTS))

    def test_view_covers_every_setting(self):
        self.assertEqual(set(GAME_VIEW), set(VIEW_DEFAULTS))
        self.assertFalse(GAME_VIEW["effects"])   # süs ateşböcekleri hedefle karışmasın

    def test_game_model(self):
        self.assertTrue(is_game_model("/x/forest.glb"))
        self.assertFalse(is_game_model("/x/araba.glb"))
        self.assertFalse(is_game_model(None))

    def test_end_text_formats_time(self):
        self.assertIn("1:05", story_end(65.4))


if __name__ == "__main__":
    unittest.main()
