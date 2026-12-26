"""off_axis.py için küçük testler (OpenGL gerektirmez). Çalıştır: python -m unittest tests.test_off_axis -v"""

import unittest

from cvision.scene.off_axis import (head_to_eye_cm, off_axis_frustum, stereo_eyes, project_to_window,
                      SCREEN_W_CM, SCREEN_H_CM, CAMERA_OFFSET_Y_CM)


class HeadToEyeTest(unittest.TestCase):
    def test_center_pose_sits_at_camera_offset(self):
        ex, ey, ez = head_to_eye_cm(0.0, 0.0, 60.0, 640, 480, 544.0)
        self.assertAlmostEqual(ex, 0.0)
        self.assertAlmostEqual(ey, CAMERA_OFFSET_Y_CM)
        self.assertAlmostEqual(ez, 60.0)

    def test_right_of_frame_is_positive_x(self):
        ex, _, _ = head_to_eye_cm(1.0, 0.0, 60.0, 640, 480, 544.0)
        self.assertGreater(ex, 0.0)


class AmplifyEyeTest(unittest.TestCase):
    def test_gain_one_changes_nothing(self):
        from cvision.scene.off_axis import amplify_eye
        self.assertEqual(amplify_eye((3.0, 12.0, 55.0), 1.0, 10.7), (3.0, 12.0, 55.0))

    def test_scales_offsets_around_neutral_point_and_keeps_distance(self):
        from cvision.scene.off_axis import amplify_eye
        ex, ey, ez = amplify_eye((4.0, 12.7, 55.0), 2.5, 10.7)
        self.assertAlmostEqual(ex, 10.0)
        self.assertAlmostEqual(ey, 10.7 + 2.0 * 2.5)
        self.assertEqual(ez, 55.0)
        self.assertEqual(amplify_eye((0.0, 10.7, 60.0), 4.0, 10.7), (0.0, 10.7, 60.0))   # nötr nokta sabit


class FrustumTest(unittest.TestCase):
    def test_centered_eye_gives_symmetric_frustum(self):
        left, right, bottom, top, near, far = off_axis_frustum((0.0, 0.0, 60.0), 1.0, 300.0)
        self.assertAlmostEqual(left, -right)
        self.assertAlmostEqual(bottom, -top)
        self.assertAlmostEqual(right, SCREEN_W_CM / 2 / 60.0)
        self.assertAlmostEqual(top, SCREEN_H_CM / 2 / 60.0)

    def test_eye_moving_right_shifts_frustum_left(self):
        left, right, *_ = off_axis_frustum((10.0, 0.0, 60.0), 1.0, 300.0)
        self.assertLess(left, -right)  # sol kenar daha uzak, sağ kenar daha yakın

    def test_zero_depth_does_not_crash(self):
        off_axis_frustum((0.0, 0.0, 0.0), 1.0, 300.0)



class StereoEyesTest(unittest.TestCase):
    def test_eyes_are_ipd_apart_and_centered_on_eye(self):
        left, right = stereo_eyes((2.0, 11.0, 60.0), 6.3)
        self.assertAlmostEqual(right[0] - left[0], 6.3)
        self.assertAlmostEqual((left[0] + right[0]) / 2.0, 2.0)
        self.assertLess(left[0], right[0])            # sol göz solda
        self.assertEqual((left[1], left[2]), (11.0, 60.0))
        self.assertEqual((right[1], right[2]), (11.0, 60.0))

class ProjectToWindowTest(unittest.TestCase):
    def test_screen_plane_points_stay_put_for_any_eye(self):
        # Ekran düzlemindeki (z=0) nokta baş nerede olursa olsun aynı pikselde kalır
        for eye in ((0.0, 0.0, 60.0), (12.0, 8.0, 45.0)):
            u, v, _ = project_to_window((SCREEN_W_CM / 4, -SCREEN_H_CM / 2, 0.0), eye, 1.0, 2000.0)
            self.assertAlmostEqual(u, 0.75)
            self.assertAlmostEqual(v, 0.0)

    def test_depth_range_and_order(self):
        eye = (0.0, 0.0, 60.0)
        near, mid, far = (project_to_window((0, 0, z), eye, 1.0, 2000.0)[2] for z in (58.999, -20.0, -1940.0))
        self.assertAlmostEqual(near, 0.0, places=2)
        self.assertLess(near, mid)
        self.assertLess(mid, far)
        self.assertAlmostEqual(far, 1.0)

    def test_behind_eye_is_none(self):
        self.assertIsNone(project_to_window((0, 0, 61.0), (0, 0, 60.0), 1.0, 2000.0))


if __name__ == "__main__":
    unittest.main()
