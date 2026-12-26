"""
Açılış menüsü - models/ klasöründeki 3B modelleri listeler, kullanıcı birini seçer.
OpenGL penceresinde çalışır: metin pygame.font ile çizilip glDrawPixels ile basılır.

Kullanım: ↑/↓ veya fare ile seç, Enter / tık ile aç, 1-9 doğrudan seçim, ESC çıkış.
"""

import glob
import os

import pygame
from pygame.locals import (QUIT, KEYDOWN, DROPFILE, MOUSEMOTION, MOUSEBUTTONDOWN, MOUSEWHEEL, VIDEORESIZE,
                           K_ESCAPE, K_q, K_UP, K_DOWN, K_LEFT, K_RIGHT, K_RETURN, K_KP_ENTER,
                           K_SPACE, K_f, KMOD_SHIFT)

from cvision.settings import ASPECT_PRESETS, nearest_aspect_index
from cvision.ui import thumbnails
from cvision.scene.environment import find_environment
from cvision.scene.model_loader import MODEL_EXTENSIONS, is_supported_model, unsupported_message
from OpenGL.GL import (glClear, glClearColor, glWindowPos2d, glDrawPixels, glEnable,
                       glBlendFunc, GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT, GL_RGBA, GL_RGB,
                       GL_UNSIGNED_BYTE, GL_BLEND, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

MODEL_PATTERNS = tuple("*" + ext for ext in MODEL_EXTENSIONS)
NO_MODEL = None  # menüde "model yok" (tel kafes oda) seçeneği
SETTINGS_ITEM = "<ayarlar>"  # menüde ayarlar ekranını açan öğe
CALIBRATION_ITEM = "<kalibrasyon>"  # menüde kalibrasyon ekranını açan öğe (kamera varken)

TITLE_COLOR = (120, 220, 255)
TEXT_COLOR = (215, 215, 225)
DIM_COLOR = (120, 120, 140)
SELECTED_COLOR = (255, 200, 60)
WARNING_COLOR = (255, 110, 90)


def guide_lines(has_camera=True):
    """:return: rehber ekranındaki (başlık, açıklama) çiftleri (OpenGL'siz, test edilebilir)"""
    if has_camera:
        first = ("1. Konum", "Ekrandan yaklaşık 60 cm uzakta otur; yüzün kameradan görünsün, iyi aydınlatılmış olsun.")
    else:
        first = ("1. Fare", "Kamera kapalı: fareyi ekranda gezdir, sahne farenin konumuna göre değişir.")
    return [
        first,
        ("2. Başını oynat", "Sağa-sola, yukarı-aşağı eğil: ekran bir pencere gibi, arkasındaki oda derinleşir."),
        ("3. Ayarlar", "Tab: ayar paneli.  Hareket etkisi zayıfsa panelden 'Hareket gücü'nü artır."),
        ("4. Mesafe", "Derinlik yanlış hissediliyorsa K ile mesafe kalibrasyonu yap." if has_camera
         else "M: sahne menüsüne dön.  P: ekran boyutu ayarı."),
        ("5. Diğer", "M: sahne menüsü   V: video kaydı   F: tam ekran   ESC: çıkış"),
    ]


def find_models(*folders):
    """:return: klasörlerdeki model dosyalarının sıralı listesi; aynı adlı dosyada ilk klasördeki kalır"""
    found = {}
    for folder in folders:
        for pattern in MODEL_PATTERNS:
            for path in glob.glob(os.path.join(folder, pattern)):
                found.setdefault(os.path.basename(path).lower(), path)
    return sorted(found.values(), key=lambda p: os.path.basename(p).lower())


def pretty_name(path):
    """'jungle_environment.glb' -> 'Jungle Environment' (mekân sahnelerinde yerleşimdeki ad)"""
    env = find_environment(path)
    if env:
        return env.title
    base = os.path.splitext(os.path.basename(path))[0]
    return " ".join(w.capitalize() for w in base.replace("-", " ").replace("_", " ").split())


def _label(path):
    if path is NO_MODEL:
        return "Tel kafes oda (model yok)", ""
    if path == CALIBRATION_ITEM:
        return "Kalibrasyon", "mesafe tahminini yüzüne göre ayarla"
    if path == SETTINGS_ITEM:
        return "Ayarlar", "ekran boyutu, kamera konumu"
    size_mb = os.path.getsize(path) / (1024 * 1024)
    return pretty_name(path), f"{os.path.basename(path)}  ·  {size_mb:.0f} MB"


def _blit_text(font, text, color, x, y_top, win_h):
    """Metni pencerenin (x, y_top) noktasına (sol üst köşe referanslı) çizer."""
    surf = font.render(text, True, color)
    data = pygame.image.tobytes(surf, "RGBA", True)   # OpenGL alttan başlar -> dikey çevrik
    glWindowPos2d(x, win_h - y_top - surf.get_height())
    glDrawPixels(surf.get_width(), surf.get_height(), GL_RGBA, GL_UNSIGNED_BYTE, data)
    return surf.get_width(), surf.get_height()


def _blit_image(rgb_bytes, width, height, x, y_top, win_h):
    """Ham RGB piksel verisini (üstten aşağı satırlar) pencerede (x, y_top) noktasına basar."""
    glWindowPos2d(x, win_h - y_top - height)
    glDrawPixels(width, height, GL_RGB, GL_UNSIGNED_BYTE, rgb_bytes)


class Menu:
    def __init__(self, renderer):
        self.renderer = renderer
        self.title_font = pygame.font.Font(None, 64)
        self.item_font = pygame.font.Font(None, 40)
        self.small_font = pygame.font.Font(None, 26)
        self._thumbs = {}      # öğe -> (rgb bayt, genişlik, yükseklik) | None
        self._scroll = 0       # listenin ilk görünen öğesi
        self._warning = None   # desteklenmeyen dosya bırakılınca menüde gösterilen uyarı

    TOP, ROW_H, THUMB_W = 130, 108, 160

    def _visible_rows(self):
        return max(1, (self.renderer.size[1] - self.TOP - 125) // self.ROW_H)   # altta yardım + uyarı satırı

    def _layout(self, n):
        """:return: görünen öğelerin (öğe_indeksi, y_üst) listesi (kaydırma uygulanmış)"""
        first = self._scroll
        return [(i, self.TOP + (i - first) * self.ROW_H) for i in range(first, min(n, first + self._visible_rows()))]

    def _keep_visible(self, selected, n):
        rows = self._visible_rows()
        if selected < self._scroll:
            self._scroll = selected
        elif selected >= self._scroll + rows:
            self._scroll = selected - rows + 1
        self._scroll = max(0, min(self._scroll, max(0, n - rows)))

    def prepare_previews(self, items):
        """
        Eksik önizlemeleri üretir (yalnızca ilk seferde birkaç saniye sürer), hepsini belleğe alır.
        Üretim modeli yükleyip bıraktığı için, o an yüklü model varsa sonda geri yüklenir.
        """
        previous = self.renderer.model_path
        todo = [it for it in items if (it is NO_MODEL or os.path.isfile(it)) and not thumbnails.has_thumbnail(it)]
        for n, item in enumerate(todo, 1):
            self.show_loading(item, f"Önizleme hazırlanıyor ({n}/{len(todo)})")
            thumbnails.ensure_thumbnail(self.renderer, item)
        if todo:
            self.renderer.load_model(previous)   # None ise modelsiz moda döner, belleği boşaltır
        for item in items:
            if item is NO_MODEL or (isinstance(item, str) and os.path.isfile(item)):
                self._thumbs[item] = thumbnails.load_thumbnail_rgb(thumbnails.thumb_path(item), self.THUMB_W)

    def _draw(self, items, selected):
        w, h = self.renderer.size
        glClearColor(0.02, 0.02, 0.06, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        x = 80
        _blit_text(self.title_font, "Hangi sahneyi açalım?", TITLE_COLOR, x, 50, h)
        for i, y in self._layout(len(items)):
            item = items[i]
            name, detail = _label(item)
            sel = i == selected
            thumb = self._thumbs.get(item)
            if thumb:
                _blit_image(thumb[0], thumb[1], thumb[2], x + 30, y, h)
            tx = x + 30 + self.THUMB_W + 28
            color = SELECTED_COLOR if sel else TEXT_COLOR
            _blit_text(self.item_font, f"{'>' if sel else ' '}", color, x, y + 20, h)
            _blit_text(self.item_font, f"{i + 1}.  {name}", color, tx, y + 14, h)
            if detail:
                _blit_text(self.small_font, detail, DIM_COLOR, tx, y + 58, h)
        if len(items) > self._visible_rows():
            _blit_text(self.small_font, f"{selected + 1} / {len(items)}", DIM_COLOR, w - 120, 60, h)
        _blit_text(self.small_font,
                   "Yukarı/Aşağı veya fare: seç    Enter / tık: aç    1-9: doğrudan    F: tam ekran    ESC: çıkış",
                   DIM_COLOR, x, h - 60, h)
        _blit_text(self.small_font, self._warning or "Başka bir model dosyasını pencereye sürükleyip bırakabilirsin.",
                   WARNING_COLOR if self._warning else DIM_COLOR, x, h - 95, h)
        pygame.display.flip()

    def _item_at(self, items, pos):
        mx, my = pos
        for i, y in self._layout(len(items)):
            if y <= my < y + self.ROW_H and mx >= 40:
                return i
        return None

    def choose(self, items, selected=0):
        """
        Menüyü gösterir ve kullanıcı seçene kadar bekler.
        :return: seçilen öğe (dosya yolu veya NO_MODEL) ya da çıkış istendiyse False
        """
        clock = pygame.time.Clock()
        self._keep_visible(selected, len(items))
        while True:
            for e in pygame.event.get():
                if e.type == QUIT:
                    return False
                if e.type == VIDEORESIZE:
                    self.renderer.resize((e.w, e.h))
                elif e.type == DROPFILE:
                    # Sürükle-bırak: dosya kopyalanmadan bulunduğu yerden açılır
                    if is_supported_model(e.file):
                        self._warning = None
                        return e.file
                    self._warning = unsupported_message(e.file)
                elif e.type == MOUSEWHEEL:
                    self._scroll = max(0, min(self._scroll - e.y, max(0, len(items) - self._visible_rows())))
                elif e.type == KEYDOWN:
                    if e.key in (K_ESCAPE, K_q):
                        return False
                    if e.key == K_f:
                        pygame.display.toggle_fullscreen()
                    elif e.key == K_UP:
                        selected = (selected - 1) % len(items)
                    elif e.key == K_DOWN:
                        selected = (selected + 1) % len(items)
                    elif e.key in (K_RETURN, K_KP_ENTER, K_SPACE):
                        return items[selected]
                    elif e.unicode.isdigit() and 1 <= int(e.unicode) <= min(9, len(items)):
                        return items[int(e.unicode) - 1]
                elif e.type == MOUSEMOTION:
                    i = self._item_at(items, e.pos)
                    if i is not None:
                        selected = i
                elif e.type == MOUSEBUTTONDOWN and e.button == 1:
                    i = self._item_at(items, e.pos)
                    if i is not None:
                        return items[i]
            self._keep_visible(selected, len(items))
            self._draw(items, selected)
            clock.tick(30)

    def edit_settings(self, settings):
        """
        Ayarlar ekranı: ↑/↓ alan seç, ←/→ değiştir (Shift: büyük adım), Enter/ESC bitir.
        settings (Settings) yerinde değiştirilir.
        :return: False ise pencere kapatıldı (çıkış istendi), aksi halde True
        """
        fields = [
            ("Ekran çapı", lambda: f'{settings.diagonal_in:.1f}"'),
            ("En/boy oranı", lambda: ASPECT_PRESETS[nearest_aspect_index(settings.aspect)][0]),
            ("Kamera, ekranın üst kenarının ne kadar üstünde", lambda: f"{settings.cam_gap_cm:.1f} cm"),
            ("Göz bebekleri arası mesafe", lambda: f"{settings.ipd_cm:.1f} cm"),
        ]

        def change(i, direction, big):
            if i == 0:
                settings.diagonal_in += direction * (1.0 if big else 0.1)
            elif i == 1:
                idx = (nearest_aspect_index(settings.aspect) + direction) % len(ASPECT_PRESETS)
                settings.aspect = ASPECT_PRESETS[idx][1]
            elif i == 2:
                settings.cam_gap_cm += direction * (1.0 if big else 0.5)
            elif i == 3:
                settings.ipd_cm += direction * (0.5 if big else 0.1)
            for name in ("diagonal_in", "cam_gap_cm", "ipd_cm"):   # kayan nokta birikmesini engelle
                setattr(settings, name, round(getattr(settings, name), 1))
            settings.clamp()

        sel = 0
        clock = pygame.time.Clock()
        while True:
            for e in pygame.event.get():
                if e.type == QUIT:
                    return False
                if e.type == VIDEORESIZE:
                    self.renderer.resize((e.w, e.h))
                elif e.type == KEYDOWN:
                    if e.key in (K_ESCAPE, K_RETURN, K_KP_ENTER):
                        return True
                    elif e.key == K_UP:
                        sel = (sel - 1) % len(fields)
                    elif e.key == K_DOWN:
                        sel = (sel + 1) % len(fields)
                    elif e.key in (K_LEFT, K_RIGHT):
                        change(sel, 1 if e.key == K_RIGHT else -1, bool(e.mod & KMOD_SHIFT))
            w, h = self.renderer.size
            glClearColor(0.02, 0.02, 0.06, 1.0)
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            _blit_text(self.title_font, "Ayarlar", TITLE_COLOR, 80, 50, h)
            for i, (name, value) in enumerate(fields):
                y = 150 + i * 62
                color = SELECTED_COLOR if i == sel else TEXT_COLOR
                tw, _ = _blit_text(self.item_font, f"{'>' if i == sel else ' '}  {name}:", color, 80, y, h)
                _blit_text(self.item_font, value(), color, 80 + tw + 24, y, h)
            sw, sh = settings.screen_cm()
            _blit_text(self.small_font, f"Hesaplanan ekran boyutu: {sw:.1f} x {sh:.1f} cm   "
                                        f"(kamera ekran merkezinin {settings.cam_offset_y_cm():.1f} cm üstünde)",
                       DIM_COLOR, 80, 150 + len(fields) * 62 + 20, h)
            _blit_text(self.small_font,
                       "Yukarı/Aşağı: alan seç    Sol/Sağ: değiştir (Shift: büyük adım)    Enter / ESC: kaydet ve dön",
                       DIM_COLOR, 80, h - 60, h)
            pygame.display.flip()
            clock.tick(30)

    def show_guide(self, has_camera=True):
        """
        İlk açılış rehberi: kısa kullanım ipuçları. Enter / Boşluk / tık ile kapanır.
        :return: False ise pencere kapatıldı (çıkış istendi), aksi halde True
        """
        lines = guide_lines(has_camera)
        clock = pygame.time.Clock()
        while True:
            for e in pygame.event.get():
                if e.type == QUIT:
                    return False
                if e.type == VIDEORESIZE:
                    self.renderer.resize((e.w, e.h))
                elif e.type == KEYDOWN:
                    if e.key in (K_RETURN, K_KP_ENTER, K_SPACE, K_ESCAPE):
                        return True
                elif e.type == MOUSEBUTTONDOWN and e.button == 1:
                    return True
            w, h = self.renderer.size
            glClearColor(0.02, 0.02, 0.06, 1.0)
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            _blit_text(self.title_font, "Nasıl kullanılır?", TITLE_COLOR, 80, 50, h)
            for i, (head, body) in enumerate(lines):
                y = 150 + i * 78
                _blit_text(self.item_font, head, SELECTED_COLOR, 80, y, h)
                _blit_text(self.small_font, body, TEXT_COLOR, 80, y + 34, h)
            _blit_text(self.small_font, "Enter / tık: başla", DIM_COLOR, 80, h - 60, h)
            pygame.display.flip()
            clock.tick(30)

    def show_loading(self, item, text=None):
        """Model yüklenirken (birkaç saniye sürebilir) bilgi ekranı."""
        w, h = self.renderer.size
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        _blit_text(self.title_font, text or "Yükleniyor...", TITLE_COLOR, 80, h // 2 - 70, h)
        _blit_text(self.item_font, _label(item)[0], TEXT_COLOR, 80, h // 2, h)
        pygame.display.flip()
        pygame.event.pump()
