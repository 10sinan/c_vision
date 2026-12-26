"""
Mekân sahneleri: maket gibi ekrana sığdırılmaz, izleyici sahnenin İÇİNDE durur ve sahne ekranı kaplar
(OpenGL'siz, test edilebilir).

Yerleşim dosya adına bağlıdır. Kullanıcının boyut/yakınlık/döndürme/eğim ayarları bunun üstüne eklenir.
"""

import os
from dataclasses import dataclass, field

from cvision.scene.off_axis import SCREEN_W_CM


@dataclass(frozen=True)
class Environment:
    title: str               # menüdeki ad
    anchor: tuple            # ekranın ortasına denk gelen nokta (model birimi)
    yaw: float               # bakış yönü, derece
    cm_per_unit: float       # model biriminden (metre) ekrandaki cm'ye ölçek
    clip_cm: float           # ekranın bu kadar önünden ötesi kesilir (yüzün önüne dal girmesin)
    fog_cm: tuple            # sisin başladığı ve her şeyi örttüğü yer: ekranın arkasına uzaklık (cm)
    horizon: tuple           # ufuk ve sis rengi
    sky: tuple               # gökyüzünün üst rengi
    exposure: float          # ışık çarpanı (modelin malzemeleri koyu)
    shadow_center: tuple     # gölge haritasının kapsadığı kürenin merkezi (cm); sahnenin tümü için
    shadow_radius: float     # tek harita çok kaba kalır, yalnızca görünen ön kısım kapsanır
    view: dict = field(default_factory=dict)   # VIEW_DEFAULTS'tan farklı başlayan görünüm ayarları


ENVIRONMENTS = {
    # "[UPDATE] Dirt Road Through Forest", 99.Miles, CC BY 4.0 (bağlantı README'de)
    "update_dirt_road_through_forest.glb": Environment(
        title="Orman",
        anchor=(20.67, 149.36, -27.5), yaw=300.0, cm_per_unit=6.0, clip_cm=10.0,
        fog_cm=(18.0, 720.0), horizon=(0.90, 0.90, 0.84), sky=(0.62, 0.74, 0.86), exposure=2.6,
        shadow_center=(0.0, 0.0, -130.0), shadow_radius=240.0,
        view={"effects": False}),   # uçuşan düz yapraklar bu gerçekçi sahnede kaba duruyor
}


def find_environment(path):
    """:return: dosyanın mekân yerleşimi ya da None (sıradan model)"""
    return ENVIRONMENTS.get(os.path.basename(path).lower()) if path else None


def screen_factor(screen_w):
    """Yerleşimler 15.6" ekranda ayarlandı; büyük ekranda sahne de aynı oranda büyür (kenarlar boş kalmasın)."""
    return screen_w / SCREEN_W_CM


def fog_range(env, eye_z, scale=1.0):
    """:return: gözden ölçülen (başlangıç, bitiş) sis mesafesi, cm. scale: boyut çarpanı (kullanıcı x ekran)"""
    start, end = env.fog_cm
    return eye_z + start * scale, eye_z + end * scale
