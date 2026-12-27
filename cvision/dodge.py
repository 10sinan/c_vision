"""
Kaçma oyununun kuralları (OpenGL'siz).

Sahnenin derinliğinden çıkan ateş topları, çıktıkları anda başın olduğu yere nişan alır: duran vurulur,
başını çeken kurtulur. İki tur vardır: RECORD (3 can, giderek hızlanır) ve SHOW (30 sn, can yok).

İki uzay kullanılır: isabet, başın GERÇEK konumuyla (cm) ölçülür; toplar ise hareket gücüyle büyütülmüş göze
göre çizilir (amplify_eye). Böylece "Hareket gücü" ayarı kaçmak için gereken hareketi değiştirmez.
"""

import math
import random
from collections import namedtuple
from dataclasses import dataclass

from cvision.scene.off_axis import amplify_eye

HIT_CM = 4.0            # baş nişan noktasından bundan az uzaklaştıysa vurulur
NEAR_MISS_CM = 6.5      # bundan yakın geçerse "kıl payı"
NEAR_MISS_SCORE = 3
MAX_DT_S = 0.1          # takılan uzun bir kare tek başına vurdurmasın
REST_S = 1.0            # oyun başında ve yüz geri gelince ilk topa kadar geçen süre
FLASH_S = 0.5           # vurulunca kızarmanın sönme süresi

ARRIVE_GAP_CM = 8.0     # top gözün bu kadar önünde "varır" (daha yakını kameranın içine girer)
START_DEPTH = 0.9       # çıkış yeri / sahne derinliği (duvarlı odada arka duvarın önünde kalır)
START_AREA = 0.25       # çıkış yeri ekranın ortasından en çok bu kadar uzakta (ekran genişliği/yüksekliği = 1)
START_RADIUS_CM = 0.9
# Çizilen dairenin yarı saydam olduğu yer / yarıçapı (Renderer._sprite_texture kenarı yumuşatır). Varışta bu
# görünen kenar isabet mesafesine denk gelir: vuran top görüşün ortasını kapatır, ıskalayan yandan kayar.
VISIBLE_EDGE = 0.81
TRAIL = 6               # top başına kuyruk parçası
TRAIL_STEP_S = 0.035

HIT, NEAR_MISS, DODGED = "hit", "near_miss", "dodged"


@dataclass(frozen=True)
class Mode:
    intro: str
    lives: int           # 0: can yok
    duration_s: float    # 0: süre sınırı yok
    ramp_s: float        # tempo bu sürede en hızlıya ulaşır
    flight: tuple        # topun uçuş süresi (ilk, en hızlı), sn
    gap: tuple           # iki top arası (ilk, en sık), sn
    rain_s: float = 0.0  # sondaki top yağmurunun süresi


RECORD = Mode("Ateş toplarından kaç: başını çek! (X: bitir)", 3, 0.0, 60.0, (2.4, 1.2), (1.8, 0.6))
SHOW = Mode("Başını çek!", 0, 30.0, 20.0, (2.4, 1.6), (2.0, 1.0), rain_s=7.0)
RAIN_GAP_S = 0.45       # daha sık olursa duran birinde saniyede 3 tam ekran parlama olur (ışığa duyarlılık sınırı)

# t0: çıkış anı, aim: başın o anki gerçek konumu, start: çıkış yeri (dünya, cm)
Ball = namedtuple("Ball", "t0 flight aim start")


def _ramp(mode, pair, t):
    k = min(1.0, t / mode.ramp_s)
    return pair[0] + (pair[1] - pair[0]) * k


def flight_s(mode, t):
    return _ramp(mode, mode.flight, t)


def gap_s(mode, t):
    if mode.rain_s and t >= mode.duration_s - mode.rain_s:
        return RAIN_GAP_S
    return _ramp(mode, mode.gap, t)


def status_text(game, best):
    """Oyun sürerken ekranın üstündeki yazı."""
    if game.waiting:
        return "Yüzün görünmüyor: oyun bekliyor"
    if game.mode.duration_s:
        left = max(0, math.ceil(game.mode.duration_s - game.elapsed))
        return f"Puan {game.score}   Süre {left}"
    return f"Puan {game.score}   Can {game.lives}   Rekor {int(best)}"


def end_text(game, best):
    """:param best: bu turdan önceki rekor"""
    if game.mode.duration_s:
        return f"Bitti! Puan {game.score}  (Z: yeniden)"
    if game.score > best:
        return f"Yeni rekor: {game.score}!  (X: yeniden)"
    return f"Oyun bitti. Puan {game.score}, rekor {int(best)}  (X: yeniden)"


class DodgeGame:
    def __init__(self, mode, rng=None):
        self.mode = mode
        self.lives = mode.lives
        self.score = 0
        self.elapsed = 0.0       # oyun süresi (yüz yokken ilerlemez)
        self.flash = 0.0         # vurulma kızarması 1..0
        self.balls = []
        self.waiting = False     # yüz yok, oyun duruyor
        self.done = False
        self._rng = rng or random.Random()
        self._next_t = REST_S

    def clear_air(self):
        """Havadaki topları siler ve kısa bir ara verir (yüz kaybolunca ya da araya menü girince)."""
        self.balls = []
        self._next_t = self.elapsed + REST_S

    def update(self, dt, head, tracking, gain, center_y, stage):
        """
        Oyunu dt saniye ilerletir.
        :param head: başın gerçek (büyütülmemiş) konumu, cm
        :param tracking: baş konumu güncel mi (değilse oyun bekler)
        :param gain, center_y: amplify_eye'a verilenler
        :param stage: (ekran genişliği, yüksekliği, sahne derinliği, duvarlı oda mı), cm
        :return: bu karede varan toplar: [(HIT | NEAR_MISS | DODGED, geçtiği yan -1 sol / +1 sağ), ...]
        """
        self.flash = max(0.0, self.flash - dt / FLASH_S)
        if self.done:
            return []
        self.waiting = not tracking
        if not tracking:
            self.clear_air()
            return []
        self.elapsed += min(dt, MAX_DT_S)
        events = []
        for ball in sorted(self.balls, key=lambda b: b.t0 + b.flight):
            if ball.t0 + ball.flight > self.elapsed:
                break
            self.balls.remove(ball)
            events.append(self._arrive(ball, head))
            if self.done:
                self.balls = []
                return events
        self._spawn(head, gain, center_y, stage)
        if self.mode.duration_s and self.elapsed >= self.mode.duration_s:
            self.done = True
        return events

    def _arrive(self, ball, head):
        dx = ball.aim[0] - head[0]
        miss = math.hypot(dx, ball.aim[1] - head[1])
        side = math.copysign(1.0, dx)
        if miss < HIT_CM:
            self.flash = 1.0
            if self.mode.lives:
                self.lives -= 1
                self.done = self.lives <= 0
            return HIT, side
        near = miss < NEAR_MISS_CM
        self.score += NEAR_MISS_SCORE if near else 1
        return (NEAR_MISS if near else DODGED), side

    def _spawn(self, head, gain, center_y, stage):
        flight = flight_s(self.mode, self.elapsed)
        if self.elapsed < self._next_t:
            return
        if self.mode.duration_s and self.elapsed + flight > self.mode.duration_s:
            return     # süre dolmadan varamayacak top çıkmaz
        self._next_t = self.elapsed + gap_s(self.mode, self.elapsed)
        # Çıkış yeri, gözden ekranın orta bölgesine giden ışının üzerindedir: baş nerede olursa olsun görünür.
        # Işın duvara çarpıyorsa top ışından ayrılmaz, daha yakından (ekrana doğru) çıkar.
        w, h, depth, walled = stage
        ex, ey, ez = amplify_eye(head, gain, center_y)
        dx = self._rng.uniform(-START_AREA, START_AREA) * w - ex
        dy = self._rng.uniform(-START_AREA, START_AREA) * h - ey
        k = (ez + START_DEPTH * depth) / ez      # ışın boyunca uzaklık; 1 = ekran düzlemi
        if walled:
            for e, d, size in ((ex, dx, w), (ey, dy, h)):
                if d:
                    k = min(k, (math.copysign(size / 2.0 - START_RADIUS_CM, d) - e) / d)
        self.balls.append(Ball(self.elapsed, flight, head, (ex + dx * k, ey + dy * k, ez * (1.0 - k))))

    @staticmethod
    def place(ball, t, gain, center_y):
        """:return: topun t anındaki (dünya konumu, yarıçapı), cm. Yalnızca t'nin fonksiyonudur."""
        k = min(1.0, max(0.0, (t - ball.t0) / ball.flight))
        target = amplify_eye(ball.aim, gain, center_y)
        path = k * (1.0 - ARRIVE_GAP_CM / (target[2] - ball.start[2]))
        pos = tuple(s + (e - s) * path for s, e in zip(ball.start, target))
        # Asıl büyüme sona kalır: uzaktayken küçük bir kıvılcım, varışta isabet mesafesi kadar
        return pos, START_RADIUS_CM + (HIT_CM * gain / VISIBLE_EDGE - START_RADIUS_CM) * k * k

    def sprites(self, gain, center_y):
        """
        Çizilecek daireler, uzaktan yakına: (konumlar, yarıçaplar, saydamlıklar). Topun gövdesi 1.0,
        kuyruk parçaları daha saydamdır.
        """
        items = []
        for ball in self.balls:
            for i in range(TRAIL + 1):
                t = self.elapsed - i * TRAIL_STEP_S
                if t < ball.t0:
                    break
                pos, radius = self.place(ball, t, gain, center_y)
                fade = 1.0 - i / (TRAIL + 1)
                items.append((pos, radius * fade, 1.0 if i == 0 else 0.5 * fade))
        items.sort(key=lambda item: item[0][2])
        return tuple(map(list, zip(*items))) if items else ([], [], [])
