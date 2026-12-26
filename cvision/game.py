"""
"Kayıp Ateşböcekleri" oyununun kuralları (OpenGL'siz).

Karanlık ormanda 5 ateşböceği sırayla saklanır. Karşıdan bakınca engelin arkasındadırlar; baş doğru
yana kayınca görünürler ve HOLD_S saniye görünür tutulunca yakalanırlar. Aynı anda tek hedef vardır:
hepsi birden dursaydı bir sağa bir sola eğilmek beşini de yakalardı.

Görünürlüğü Renderer derinlik tamponundan ölçer; bu modül yalnızca sonucu (visible) kullanır.
"""

import os

from cvision.tracking.signal_filter import decay_toward

GAME_MODEL = "forest.glb"
# Saklanma yerleri bu görünüme göre ölçüldü; değişirse SPOTS yeniden aranmalı.
GAME_VIEW = {"model_scale": 1.0, "cover": False, "depth": 2.0, "yaw": -30.0, "pitch": 0.0,
             "effects": False, "fx_density": 0.0, "fx_kind": 0, "look": 0, "shadows": True,
             "popout": True, "room": True}

HOLD_S = 1.0          # yakalamak için görünür tutma süresi
DECAY = 0.5           # görünmezken sayaç bu hızla azalır (iğne yapraklardaki titreme sıfırlamasın)
MAX_DT_S = 0.1        # takılan uzun bir kare tek başına yakalatmasın
START_LIGHT = 0.25    # oyunun başındaki aydınlık (1 = normal sahne)
LIGHT_TAU_S = 0.67    # aydınlığın hedefe yaklaşma zaman sabiti
MIN_HINT = 0.15       # karşıdan bakarken de belli belirsiz görünen ipucu ışığı

# (konum, doğru açı): konum model birimiyle, model merkezine göre ve dünya eksenlerinde (ekran boyutu
# değişince modelle ölçeklenir); doğru açı = gözün x'i (cm). Yanlar dönüşümlü olmalı.
SPOTS = (
    ((4.343, -4.964, -3.048), 12.0),      # kulübenin sağ yanı
    ((-6.503, -1.932, -2.583), -12.0),    # soldaki ağacın arkası
    ((7.310, -3.357, -10.003), 13.0),     # sağdaki gövdenin arkası
    ((5.368, -2.263, -0.976), -12.0),     # kulübenin üstü, sağ ağacın dibi
    ((6.791, 3.321, -4.105), 13.0),       # sağdaki ağacın yukarısı
)
STORY = (   # STORY[0] başlangıçta, STORY[i] i. ateşböceği yakalanınca gösterilir
    "Ormanın ışığı söndü. Başını oynat, saklanan ateşböceklerini bul.",
    "Biri uyandı! Arkadaşlarını çok merak ediyor.",
    "İki ışık yan yana. Kulübe yeniden seçiliyor.",
    "Üçüncüsü de geldi. Karanlık geri çekiliyor.",
    "Yalnızca biri kaldı. En yükseğe o saklandı.",
)


def is_game_model(path):
    return path is not None and os.path.basename(path).lower() == GAME_MODEL


def story_end(seconds):
    s = int(seconds)
    return f"Orman yeniden aydınlandı! Süren: {s // 60}:{s % 60:02d}  (Y: çık)"


class FireflyGame:
    def __init__(self):
        self.found = 0
        self.hold = 0.0        # hedefin görünür tutulduğu süre
        self.elapsed = 0.0     # oyun süresi (yüz yokken ve menülerde ilerlemez)
        self.light = START_LIGHT

    @property
    def done(self):
        return self.found >= len(SPOTS)

    def marker(self, eye_x):
        """
        Çizilecek hedef: (SPOTS birimiyle konum, ipucu gücü, yakalama oranı 0..1) ya da oyun bittiyse None.
        İpucu ışığı (MIN_HINT..1) göz doğru açıya yaklaştıkça güçlenir.
        """
        if self.done:
            return None
        pos, best_x = SPOTS[self.found]
        k = min(1.0, max(0.0, eye_x / best_x))
        return pos, MIN_HINT + (1.0 - MIN_HINT) * k, self.hold / HOLD_S

    def update(self, dt, visible, tracking):
        """
        Oyunu dt saniye ilerletir.
        :param visible: hedef şu an oyuncunun gözünden görünüyor mu
        :param tracking: baş konumu güncel mi (değilse oyun bekler)
        :return: yeni gösterilecek hikâye cümlesi ya da None
        """
        dt = min(dt, MAX_DT_S)
        goal = START_LIGHT + (1.0 - START_LIGHT) * self.found / len(SPOTS)
        (self.light,) = decay_toward((self.light,), (goal,), dt, LIGHT_TAU_S)
        if self.done or not tracking:
            return None
        self.elapsed += dt
        self.hold = self.hold + dt if visible else max(0.0, self.hold - DECAY * dt)
        if self.hold < HOLD_S:
            return None
        self.found += 1
        self.hold = 0.0
        return story_end(self.elapsed) if self.done else STORY[self.found]
