"""dodge.py testleri (OpenGL, ses ve kamera gerekmez)."""
import itertools
import random
import unittest

from cvision.dodge import (DodgeGame, RECORD, SHOW, HIT_CM, NEAR_MISS_CM, HIT, NEAR_MISS, DODGED, REST_S,
                           ARRIVE_GAP_CM, VISIBLE_EDGE, flight_s, gap_s, status_text, end_text)
from cvision.scene.off_axis import amplify_eye, project_to_window

DT = 1 / 60
CENTER_Y = 10.0
HEAD = (0.0, CENTER_Y, 60.0)
STAGE = (34.5, 19.4, 31.0, True)      # duvarlı oda
OPEN_STAGE = (34.5, 19.4, 60.0, False)
GAIN = 2.5


def new_game(mode, seed=1):
    return DodgeGame(mode, random.Random(seed))


def step(game, head=HEAD, dt=DT, tracking=True, gain=GAIN, stage=STAGE):
    return game.update(dt, head, tracking, gain, CENTER_Y, stage)


def moved(cm):
    return HEAD[0] + cm, HEAD[1], HEAD[2]


def first_ball(game, head=HEAD, **kw):
    while not game.balls:
        step(game, head, **kw)
    return game.balls[0]


def first_result(game, head, **kw):
    """İlk top HEAD'e nişan alır, sonra baş head'e gider. :return: ilk olay"""
    first_ball(game, **kw)
    for _ in range(1000):
        events = step(game, head, **kw)
        if events:
            return events[0]
    raise AssertionError("top varmadı")


class TestRules(unittest.TestCase):
    def test_standing_still_loses_all_lives(self):
        g = new_game(RECORD)
        hits = 0
        for _ in range(60 * 30):
            hits += sum(kind == HIT for kind, _ in step(g))
        self.assertEqual((hits, g.lives, g.done, g.score), (3, 0, True, 0))

    def test_result_depends_on_distance(self):
        for cm, kind, score in ((HIT_CM - 0.1, HIT, 0), (HIT_CM + 0.1, NEAR_MISS, 3),
                                (NEAR_MISS_CM + 0.1, DODGED, 1)):
            g = new_game(RECORD)
            self.assertEqual(first_result(g, moved(cm))[0], kind)
            self.assertEqual(g.score, score)
            self.assertEqual(g.lives, 2 if kind == HIT else 3)

    def test_needed_movement_does_not_depend_on_gain(self):
        for gain in (0.5, 1.0, 6.0):
            self.assertEqual(first_result(new_game(RECORD), moved(HIT_CM - 0.1), gain=gain)[0], HIT)
            self.assertEqual(first_result(new_game(RECORD), moved(HIT_CM + 0.1), gain=gain)[0], NEAR_MISS)

    def test_leaning_back_is_not_a_dodge(self):
        self.assertEqual(first_result(new_game(RECORD), (0.0, CENTER_Y, 80.0))[0], HIT)

    def test_ducking_is_a_dodge(self):
        for cm, kind in ((HIT_CM - 0.1, HIT), (HIT_CM + 0.1, NEAR_MISS)):
            self.assertEqual(first_result(new_game(RECORD), (0.0, CENTER_Y - cm, 60.0))[0], kind)

    def test_side_is_where_the_ball_passes(self):
        self.assertEqual(first_result(new_game(RECORD), moved(8.0))[1], -1.0)   # baş sağa: top soldan geçer
        self.assertEqual(first_result(new_game(RECORD), moved(-8.0))[1], 1.0)

    def test_nothing_happens_after_the_end(self):
        g = new_game(RECORD)
        while not g.done:
            step(g)
        elapsed = g.elapsed
        self.assertEqual([step(g) for _ in range(300)], [[]] * 300)
        self.assertEqual((g.elapsed, g.lives, g.balls), (elapsed, 0, []))


class TestShow(unittest.TestCase):
    def test_no_lives_and_ends_on_time(self):
        g = new_game(SHOW)
        hits = 0
        while not g.done:
            hits += sum(kind == HIT for kind, _ in step(g))
            self.assertLess(g.elapsed, SHOW.duration_s + 0.2)
        self.assertGreater(hits, 3)
        self.assertGreaterEqual(g.elapsed, SHOW.duration_s)
        self.assertEqual(g.balls, [])

    def test_ends_with_a_rain_of_balls(self):
        self.assertLess(gap_s(SHOW, SHOW.duration_s - 1.0), 0.5 * gap_s(SHOW, 15.0))


class TestTempo(unittest.TestCase):
    def test_record_speeds_up_to_a_limit(self):
        times = [flight_s(RECORD, t) for t in range(0, 300, 5)]
        self.assertEqual((times[0], times[-1]), (2.4, 1.2))
        self.assertEqual(times, sorted(times, reverse=True))
        gaps = [gap_s(RECORD, t) for t in range(0, 300, 5)]
        self.assertEqual(gaps, sorted(gaps, reverse=True))
        self.assertGreater(gaps[-1], 0.0)


class TestPause(unittest.TestCase):
    def test_lost_face_stops_clock_and_clears_the_air(self):
        g = new_game(RECORD)
        first_ball(g)
        elapsed = g.elapsed
        for _ in range(300):
            self.assertEqual(step(g, tracking=False), [])
        self.assertEqual((g.elapsed, g.lives, g.balls, g.waiting), (elapsed, 3, [], True))
        # Dönüşte hemen top gelmez
        while not g.balls:
            step(g)
        self.assertFalse(g.waiting)
        self.assertGreaterEqual(g.elapsed - elapsed, REST_S - DT)

    def test_flash_fades_even_without_a_face(self):
        g = new_game(RECORD)
        first_result(g, HEAD)
        self.assertEqual(g.flash, 1.0)
        for _ in range(120):
            step(g, tracking=False)
        self.assertEqual(g.flash, 0.0)

    def test_flash_fades_after_the_end(self):
        g = new_game(RECORD)
        while not g.done:
            step(g)
        self.assertGreater(g.flash, 0.0)
        for _ in range(120):
            step(g)
        self.assertEqual(g.flash, 0.0)

    def test_long_frame_is_limited(self):
        g = new_game(RECORD)
        first_ball(g)
        self.assertEqual(step(g, dt=30.0), [])
        self.assertLess(g.elapsed, REST_S + 0.5)


class TestFlight(unittest.TestCase):
    def test_starts_on_screen_and_inside_the_room(self):
        heads = [(x, y, z) for x in (-14.0, 0.0, 6.0) for y in (-3.0, CENTER_Y, 22.0) for z in (30.0, 60.0)]
        for head, stage, gain, seed in itertools.product(heads, (STAGE, OPEN_STAGE), (0.5, GAIN, 6.0), range(10)):
            start = first_ball(new_game(RECORD, seed), head, stage=stage, gain=gain).start
            u, v, _ = project_to_window(start, amplify_eye(head, gain, CENTER_Y), 1.0, 2000.0)
            self.assertTrue(0 <= u <= 1 and 0 <= v <= 1, (head, stage, gain, u, v))
            self.assertTrue(-stage[2] < start[2] < 0.0, (head, stage, gain, start))
            if stage[3]:
                self.assertLess(abs(start[0]), stage[0] / 2)
                self.assertLess(abs(start[1]), stage[1] / 2)

    def test_ball_stays_put_on_screen_for_a_still_head(self):
        # Üstüne gelen cisim ekranda yerinde durup büyür: "bana geliyor" hissi buradan gelir
        head = (10.0, CENTER_Y, 60.0)
        eye = amplify_eye(head, GAIN, CENTER_Y)
        g = new_game(RECORD)
        ball = first_ball(g, head)
        u0, v0, _ = project_to_window(ball.start, eye, 1.0, 2000.0)
        for k in (0.3, 0.7, 1.0):
            pos, _ = g.place(ball, ball.t0 + k * ball.flight, GAIN, CENTER_Y)
            u, v, _ = project_to_window(pos, eye, 1.0, 2000.0)
            self.assertAlmostEqual(u, u0)
            self.assertAlmostEqual(v, v0)
        self.assertAlmostEqual(eye[2] - pos[2], ARRIVE_GAP_CM)

    def test_ball_grows_to_match_the_hit_distance(self):
        g = new_game(RECORD)
        ball = first_ball(g)
        radii = [g.place(ball, ball.t0 + k * ball.flight, GAIN, CENTER_Y)[1] for k in (0, 0.5, 1)]
        self.assertEqual(radii, sorted(radii))
        # Görünen kenar isabet mesafesinde: vuran top görüşün ortasını kapatır, ıskalayan kapatmaz
        self.assertAlmostEqual(radii[-1] * VISIBLE_EDGE, HIT_CM * GAIN)

    def test_sprites_are_far_to_near_with_matching_sizes(self):
        g = new_game(SHOW)
        while len(g.balls) < 3:
            step(g, moved(9.0))
        pos, radius, alpha = g.sprites(GAIN, CENTER_Y)
        self.assertEqual(len(pos), len(radius))
        self.assertEqual(len(pos), len(alpha))
        z = [p[2] for p in pos]
        self.assertEqual(z, sorted(z))
        self.assertEqual(sum(a == 1.0 for a in alpha), len(g.balls))   # gövdeler tam, kuyruk saydam

    def test_no_sprites_without_balls(self):
        self.assertEqual(new_game(RECORD).sprites(GAIN, CENTER_Y), ([], [], []))


class TestText(unittest.TestCase):
    def test_status(self):
        g = new_game(RECORD)
        self.assertEqual(status_text(g, 40), "Puan 0   Can 3   Rekor 40")
        self.assertEqual(status_text(new_game(SHOW), 40), "Puan 0   Süre 30")
        step(g, tracking=False)
        self.assertIn("görünmüyor", status_text(g, 40))

    def test_end(self):
        g = new_game(RECORD)
        g.score = 12
        self.assertIn("Yeni rekor: 12", end_text(g, 11.0))
        self.assertIn("rekor 12 ", end_text(g, 12.0))     # eşitlemek rekor değil
        self.assertNotIn("ekor", end_text(new_game(SHOW), 0.0))


if __name__ == "__main__":
    unittest.main()
