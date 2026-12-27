"""sound.py testleri (ses aygıtı gerekmez)."""
import unittest
from unittest import mock

import numpy as np

from cvision.output import sound

RATE = 44100


class SynthTest(unittest.TestCase):
    def test_every_sound_is_audible_and_not_clipped(self):
        for name, make in sound.SOUNDS.items():
            wave = make(RATE)
            self.assertEqual(wave.ndim, 1, name)
            self.assertTrue(np.all(np.isfinite(wave)), name)
            self.assertGreater(np.abs(wave).max(), 0.05, name)
            self.assertLessEqual(np.abs(wave).max(), 1.0, name)

    def test_effects_start_and_end_silent(self):   # yoksa "çıt" sesi duyulur
        for name in set(sound.SOUNDS) - {sound.WIND}:
            wave = sound.SOUNDS[name](RATE)
            self.assertLess(abs(wave[0]), 0.02, name)
            self.assertLess(abs(wave[-1]), 0.02, name)

    def test_wind_loops_without_a_jump(self):
        wave = sound.SOUNDS[sound.WIND](RATE)
        self.assertLess(abs(wave[0] - wave[-1]), 2 * np.abs(np.diff(wave)).max())

    def test_samples_are_stereo_int16(self):
        data = sound.to_samples(np.array([0.0, 1.0, -1.0]))
        self.assertEqual((data.dtype, data.shape), (np.int16, (3, 2)))
        self.assertEqual(data[1].tolist(), [32767, 32767])


class PanTest(unittest.TestCase):
    def test_sides(self):
        left, right = sound.pan(-1.0)
        self.assertGreater(left, 2 * right)
        np.testing.assert_allclose(sound.pan(1.0), (right, left))
        self.assertAlmostEqual(*sound.pan(0.0))
        for side in (-1.0, 0.0, 1.0):
            a, b = sound.pan(side)
            self.assertAlmostEqual(a * a + b * b, 1.0)   # yön değişince ses gücü aynı kalır


class NoDeviceTest(unittest.TestCase):
    def test_silent_when_audio_cannot_open(self):
        with mock.patch.object(sound.pygame.mixer, "get_init", return_value=None), \
             mock.patch.object(sound.pygame.mixer, "init", side_effect=sound.pygame.error("aygıt yok")):
            s = sound.Sounds()
        s.play(sound.HIT)
        s.wind(True)
        s.wind(False)


if __name__ == "__main__":
    unittest.main()
