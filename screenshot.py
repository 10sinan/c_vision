"""
Ekran görüntüsü (F12): sahne karesini goruntuler/ klasörüne PNG olarak kaydeder (OpenGL'siz, test edilebilir).
Kareyi renderer.grab_frame() verir; panel ve mesajlar kareye girmez.
"""

import os
from datetime import datetime

import cv2

SCREENSHOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "goruntuler")


def screenshot_path(directory, when, exists=os.path.exists):
    """:return: directory/ekran_YYYYMMDD_HHMMSS.png; aynı saniyede ikinci kez alınırsa _2, _3 ... eklenir"""
    base = os.path.join(directory, when.strftime("ekran_%Y%m%d_%H%M%S"))
    path, n = base + ".png", 2
    while exists(path):
        path, n = f"{base}_{n}.png", n + 1
    return path


def save_screenshot(rgb, directory=SCREENSHOTS_DIR, when=None):
    """
    :param rgb: (yükseklik, genişlik, 3) uint8 RGB dizisi (grab_frame çıktısı)
    :return: kaydedilen dosyanın yolu
    """
    os.makedirs(directory, mode=0o700, exist_ok=True)
    try:
        os.chmod(directory, 0o700)   # klasör önceden varsa da yalnızca sahibi
    except OSError as exc:
        print("[UYARI] Görüntü klasörünün izni daraltılamadı:", exc)
    path = screenshot_path(directory, when or datetime.now())
    if not cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"PNG yazılamadı: {path}")
    return path
