"""environment.py için testler (OpenGL gerektirmez). Çalıştır: python -m unittest tests.test_environment -v"""

import unittest

from cvision.scene.environment import ENVIRONMENTS, find_environment, fog_range, screen_factor
from cvision.scene.shadows import SHADOW_SIZE
from cvision.scene.view_config import parse_view
from cvision.ui.menu import pretty_name

FOREST = "update_dirt_road_through_forest.glb"


class EnvironmentTest(unittest.TestCase):
    def test_found_by_file_name_in_any_folder(self):
        env = ENVIRONMENTS[FOREST]
        self.assertIs(find_environment("/bir/yer/" + FOREST), env)
        self.assertIs(find_environment(FOREST.upper()), env)

    def test_ordinary_models_have_none(self):
        self.assertIsNone(find_environment("models/forest.glb"))
        self.assertIsNone(find_environment(None))

    def test_menu_shows_scene_title(self):
        self.assertEqual(pretty_name("models/" + FOREST), "Orman")
        self.assertEqual(pretty_name("models/forest.glb"), "Forest")

    def test_fog_starts_behind_screen_and_follows_scale(self):
        env = ENVIRONMENTS[FOREST]
        start, end = fog_range(env, 60.0)
        self.assertTrue(60.0 < start < end)
        start2, end2 = fog_range(env, 60.0, scale=2.0)
        self.assertAlmostEqual(end2 - start2, 2.0 * (end - start))

    def test_scene_grows_with_screen(self):
        self.assertAlmostEqual(screen_factor(34.5), 1.0)
        self.assertAlmostEqual(screen_factor(69.0), 2.0)

    def test_layouts_are_usable(self):
        for name, env in ENVIRONMENTS.items():
            with self.subTest(name):
                self.assertEqual(name, name.lower())           # arama küçük harfle yapılır
                self.assertGreater(env.cm_per_unit, 0.0)
                self.assertEqual(parse_view(env.view, 1, 1), env.view)      # yalnızca bilinen, geçerli ayarlar
                self.assertTrue(0.0 <= env.clip_cm < 30.0)     # kesim düzlemi izleyicinin önünde kalmalı
                self.assertLess(2 * env.shadow_radius / SHADOW_SIZE, 0.5)   # gölge haritası cm altı ayrıntıda


if __name__ == "__main__":
    unittest.main()
