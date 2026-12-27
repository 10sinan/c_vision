"""
Renderer - Pygame + PyOpenGL ile off-axis sahne çizimi.
Model yoksa: ekranın arkasına uzanan tel kafes oda ve dönen küp.
Model varsa (--model): dokulu 3B sahne; ekran bir pencere gibi davranır.
"""

import os

import numpy as np
import pygame
from pygame.locals import DOUBLEBUF, OPENGL, RESIZABLE
from OpenGL.GL import (
    glClear, glClearColor, glColor4f, glBegin, glEnd, glVertex3f, glLineWidth,
    glMatrixMode, glLoadIdentity, glFrustum, glTranslatef, glRotatef, glScalef,
    glPushMatrix, glPopMatrix, glViewport, glEnable, glDisable, glBlendFunc,
    glLightfv, glLightModeli, glAlphaFunc, glGenLists, glNewList, glEndList,
    glCallList, glGenTextures, glBindTexture, glTexImage2D, glTexParameteri,
    glPixelStorei, glEnableClientState, glDisableClientState, glVertexPointer,
    glNormalPointer, glTexCoordPointer, glColorPointer, glDrawElements,
    GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT, GL_LINES, GL_PROJECTION,
    GL_MODELVIEW, GL_BLEND, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_LINE_SMOOTH,
    GL_TRIANGLES, GL_COMPILE, GL_LIGHTING, GL_LIGHT0, GL_COLOR_MATERIAL,
    GL_DEPTH_TEST, GL_POSITION, GL_DIFFUSE, GL_AMBIENT, GL_NORMALIZE,
    GL_LIGHT_MODEL_TWO_SIDE, GL_TRUE, GL_ALPHA_TEST, GL_GREATER, GL_TEXTURE_2D,
    GL_RGBA, GL_UNSIGNED_BYTE, GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER,
    GL_LINEAR, GL_LINEAR_MIPMAP_LINEAR, GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T,
    GL_REPEAT, GL_GENERATE_MIPMAP, GL_UNPACK_ALIGNMENT, GL_VERTEX_ARRAY,
    GL_NORMAL_ARRAY, GL_TEXTURE_COORD_ARRAY, GL_COLOR_ARRAY, GL_FLOAT,
    GL_UNSIGNED_INT, glClipPlane, GL_CLIP_PLANE0, glDeleteLists, glDeleteTextures,
    glReadPixels, glReadBuffer, GL_RGB, GL_BACK, glDepthMask, GL_FALSE, GL_TRUE as _GL_TRUE,
    GL_ONE, GL_TRIANGLE_FAN, glNormal3f,
    GL_LIGHT1, GL_LIGHT_MODEL_AMBIENT, glLightModelfv, GL_SPECULAR, GL_FOG, GL_FOG_MODE, GL_LINEAR,
    GL_FOG_START, GL_FOG_END, GL_FOG_COLOR, glFogi, glFogf, glFogfv, glGetIntegerv, GL_VIEWPORT,
    glDrawArrays, GL_QUADS, glColorMask, GL_DEPTH_COMPONENT,
)

from cvision.scene.model_loader import load_model, model_bounds
from cvision.scene.off_axis import off_axis_frustum, stereo_eyes, project_to_window, SCREEN_W_CM, SCREEN_H_CM   # varsayılan ekran boyutu
from cvision.scene.effects import Effects, KIND_NAMES
from cvision.scene.shadows import Shadows
from cvision.scene.environment import find_environment, fog_range, screen_factor
from cvision.scene.room_grid import wall_segments
from cvision.scene.view_config import VIEW_DEFAULTS, load_view, save_view

ROOM_DEPTH_CM = 40.0
GRID_STEPS = 8            # duvarlardaki derinlik çizgisi sayısı
NEAR, FAR = 1.0, 2000.0
MODEL_GAP_CM = 2.0        # modelin ön yüzü ekran camının bu kadar arkasında durur (popout kapalıyken)
MAX_POPOUT_CM = 18.0      # popout açıkken modelin ön yüzü ekrandan en çok bu kadar öne çıkar
ROOM_DEPTH_RATIO = 0.9    # oda modunda kutu odanın derinliği / ekran genişliği
ROOM_FILL = 0.8           # oda modunda model, odanın en çok bu kadarını kaplar (boyut çarpanından önce)
ROOM_WALL_COLOR = (0.93, 0.92, 0.89)
ROOM_LINE_SHADE = 0.55    # ızgara çizgilerinin duvar rengine göre koyuluğu
ROOM_GRID = 10            # duvar başına ızgara bölmesi (köşe karartması için)
MAX_TEXTURE_PX = 2048     # bundan büyük dokular küçültülür
# Model başına görünüm ayarları ve varsayılanları (VIEW_DEFAULTS): view_config.py
# Işık/sis ön ayarları (O tuşu). ambient: genel dolgu, key: ana ışık, fill: karşı yönden zayıf soğuk ışık,
# fog: en uzak noktada sisin gücü (0 = sis yok). Sis derinlik ipucudur: uzak parçalar karanlık havaya karışır.
LOOKS = (
    {"name": "Doğal", "ambient": (0.32, 0.34, 0.40), "key": (0.85, 0.82, 0.72), "fill": (0.22, 0.28, 0.40), "fog": 0.6, "shadow": 0.70},
    {"name": "Yumuşak", "ambient": (0.55, 0.55, 0.58), "key": (0.55, 0.55, 0.50), "fill": (0.15, 0.15, 0.20), "fog": 0.0, "shadow": 0.35},
    {"name": "Dramatik", "ambient": (0.16, 0.18, 0.26), "key": (1.00, 0.92, 0.75), "fill": (0.10, 0.14, 0.25), "fog": 1.0, "shadow": 0.90},
)
# Dünyaya sabit ana ışık yönü (sağ, yukarı, kullanıcıya doğru); efektlerdeki yaprak gölgelendirmesiyle aynı
KEY_LIGHT_DIR = (0.4, 0.9, 0.5)
FILL_LIGHT_DIR = (-0.7, -0.3, 0.6)
FOG_COLOR = (0.03, 0.05, 0.10)
FIREFLY_COLOR = (0.75, 1.0, 0.35)
OPEN_STAGE_DEPTH_CM = 60.0   # kaçma oyunu: duvarlı oda yokken toplar ekranın bu kadar arkasından çıkar
FIREFLY_PATCH_PX = 5      # oyunda ateşböceğinin görünürlüğü bu kadar piksellik karede ölçülür (tek sayı)


def _line(a, b):
    glVertex3f(*a)
    glVertex3f(*b)


def _draw_room(screen_w, screen_h):
    w, h, d = screen_w / 2.0, screen_h / 2.0, ROOM_DEPTH_CM
    glBegin(GL_LINES)
    # Duvar kenarları (ekrandan arka duvara)
    glColor4f(0.1, 0.8, 1.0, 1.0)
    for sx in (-1, 1):
        for sy in (-1, 1):
            _line((sx * w, sy * h, 0), (sx * w, sy * h, -d))
    # Arka duvar çerçevesi
    for (x1, y1, x2, y2) in ((-w, -h, w, -h), (w, -h, w, h), (w, h, -w, h), (-w, h, -w, -h)):
        _line((x1, y1, -d), (x2, y2, -d))
    # Derinlik ipuçları: her kademede çerçeve halkası (soluk)
    glColor4f(0.1, 0.8, 1.0, 0.35)
    for i in range(1, GRID_STEPS):
        z = -d * i / GRID_STEPS
        _line((-w, -h, z), (w, -h, z)); _line((w, -h, z), (w, h, z))
        _line((w, h, z), (-w, h, z));   _line((-w, h, z), (-w, -h, z))
    glEnd()


def _draw_sky(horizon, top):
    """Ekranı kaplayan gökyüzü geçişi (alt kenar ufuk rengi). Derinlik yazmaz, sahneden önce çizilir."""
    for mode in (GL_PROJECTION, GL_MODELVIEW):
        glMatrixMode(mode)
        glPushMatrix()
        glLoadIdentity()
    glBegin(GL_QUADS)
    glColor4f(*horizon, 1.0)
    glVertex3f(-1.0, -1.0, 0.0)
    glVertex3f(1.0, -1.0, 0.0)
    glColor4f(*top, 1.0)
    glVertex3f(1.0, 1.0, 0.0)
    glVertex3f(-1.0, 1.0, 0.0)
    glEnd()
    for mode in (GL_PROJECTION, GL_MODELVIEW):
        glMatrixMode(mode)
        glPopMatrix()


def _draw_cube(center, size):
    s = size / 2.0
    cx, cy, cz = center
    v = [(cx + dx * s, cy + dy * s, cz + dz * s)
         for dz in (1, -1) for dy in (-1, 1) for dx in (-1, 1)]
    # v[0..3] ön yüz, v[4..7] arka yüz
    edges = ((0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4),
             (0, 4), (1, 5), (2, 6), (3, 7))
    glBegin(GL_LINES)
    glColor4f(1.0, 0.75, 0.15, 1.0)
    for a, b in edges:
        _line(v[a], v[b])
    glEnd()


def _draw_arrays(mode, verts, colors, uvs=None):
    """
    Köşe dizilerini tek bir glDrawArrays çağrısıyla çizer (glBegin/glVertex döngüsü yerine: Python'dan
    her köşe için ayrı GL çağrısı yapmak efektlerde kare başına milisaniyeler harcıyordu).
    verts (N,3), colors (N,4), uvs (N,2) | None.
    """
    verts = np.ascontiguousarray(verts, np.float32)
    colors = np.ascontiguousarray(colors, np.float32)
    states = (GL_VERTEX_ARRAY, GL_COLOR_ARRAY) + ((GL_TEXTURE_COORD_ARRAY,) if uvs is not None else ())
    for state in states:
        glEnableClientState(state)
    glVertexPointer(3, GL_FLOAT, 0, verts)
    glColorPointer(4, GL_FLOAT, 0, colors)
    if uvs is not None:
        uvs = np.ascontiguousarray(uvs, np.float32)
        glTexCoordPointer(2, GL_FLOAT, 0, uvs)
    glDrawArrays(mode, 0, len(verts))
    for state in states:
        glDisableClientState(state)


def _upload_texture(image):
    """PIL görüntüsünü OpenGL dokusuna yükler (mipmap'li). :return: doku kimliği"""
    img = image.convert("RGBA")
    if max(img.size) > MAX_TEXTURE_PX:
        k = MAX_TEXTURE_PX / max(img.size)
        img = img.resize((max(1, int(img.width * k)), max(1, int(img.height * k))))
    # trimesh UV'leri sol-alt kökenli; PIL satırları yukarıdan başlar -> dikey çevir
    data = img.transpose(1).tobytes()  # 1 = FLIP_TOP_BOTTOM
    tex = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, tex)
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_GENERATE_MIPMAP, GL_TRUE)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, img.width, img.height, 0,
                 GL_RGBA, GL_UNSIGNED_BYTE, data)
    return tex


def _compile_model(parts):
    """Tüm parçaları dokularıyla birlikte tek bir display list'e derler (hızlı çizim).
    :return: (display list kimliği, doku kimlikleri)"""
    # Önce dokular yüklenir; aynı görüntüyü paylaşan parçalar tek doku kullanır
    textures = {}
    for p in parts:
        if p["image"] is not None and id(p["image"]) not in textures:
            textures[id(p["image"])] = _upload_texture(p["image"])

    # Dokusuz parçalar 1x1 beyaz doku kullanır: gölge shader'ı her parçada doku okur,
    # sabit-fonksiyonlu hatta beyazla çarpmak rengi değiştirmez.
    white = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, white)
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, b"\xff\xff\xff\xff")
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)

    lst = glGenLists(1)
    glNewList(lst, GL_COMPILE)
    glEnableClientState(GL_VERTEX_ARRAY)
    glEnableClientState(GL_NORMAL_ARRAY)
    for p in parts:
        # Dizi verisi derleme anında listeye kopyalanır
        glVertexPointer(3, GL_FLOAT, 0, p["vertices"])
        glNormalPointer(GL_FLOAT, 0, p["normals"])
        glColor4f(*p["color"])
        textured = p["image"] is not None
        if textured:
            glEnable(GL_TEXTURE_2D)
            glBindTexture(GL_TEXTURE_2D, textures[id(p["image"])])
            glEnableClientState(GL_TEXTURE_COORD_ARRAY)
            glTexCoordPointer(2, GL_FLOAT, 0, p["uv"])
        else:
            glEnable(GL_TEXTURE_2D)
            glBindTexture(GL_TEXTURE_2D, white)
        if p["vcolors"] is not None:
            glEnableClientState(GL_COLOR_ARRAY)
            glColorPointer(4, GL_FLOAT, 0, p["vcolors"])
        glDrawElements(GL_TRIANGLES, p["faces"].size, GL_UNSIGNED_INT, p["faces"])
        if textured:
            glDisableClientState(GL_TEXTURE_COORD_ARRAY)
        if p["vcolors"] is not None:
            glDisableClientState(GL_COLOR_ARRAY)
    glDisable(GL_TEXTURE_2D)
    glDisableClientState(GL_NORMAL_ARRAY)
    glDisableClientState(GL_VERTEX_ARRAY)
    glEndList()
    return lst, list(textures.values()) + [white]


class Renderer:
    def __init__(self, size=(1280, 720), model_path=None):
        pygame.init()
        pygame.display.set_caption("Parallaks")
        self.size = size
        pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
        pygame.display.set_mode(size, DOUBLEBUF | OPENGL | RESIZABLE)
        glClearColor(0.02, 0.02, 0.06, 1.0)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glEnable(GL_LINE_SMOOTH)
        glLineWidth(1.8)
        self.angle = 0.0
        self.screen_w, self.screen_h = SCREEN_W_CM, SCREEN_H_CM   # fiziksel ekran (cm); set_screen() ile değişir
        self._ext = None            # yüklü modelin boyutları (ölçek hesabı için)

        self.model_list = None
        self.model_path = None
        self.env = None             # mekân sahnesinin yerleşimi (environment.py); sıradan modelde None
        self._textures = []
        self.show_room = True
        # Görünüm ayarları (VIEW_DEFAULTS):
        #   model_scale  boyut çarpanı
        #   cover        True: ekranı boşluksuz doldur (kenarlar kesilir), False: sığdır
        #   depth        sahneyi ekrana doğru (+) / uzağa (-) kaydırma, cm
        #   yaw          sahneyi dikey eksen etrafında döndürme, derece
        #   pitch        sahneyi öne/arkaya eğme, derece (+: üstten bakış)
        #   popout       True: modelin ORTASI ekran düzlemindedir ve cam kesimi yoktur -> baş oynayınca
        #                sahne yerinde durur, ön taraf ekrandan taşar, yanları/arkası görünür.
        #                False: model tümüyle camın arkasında (pencereden bakış; kapalı ortamlar için)
        #   room         True: ekranın arkasında duvarlı bir kutu oda çizilir, model odanın içinde zeminde
        #                durur (cover/popout yok sayılır). Duvarlar derinlik ipucudur: baş oynayınca
        #                oda ekrana sabit bir pencerenin arkasında gerçek bir kutu gibi görünür.
        #   effects      ekrandan taşan yaprak + toz efektleri açık mı
        #   fx_density   efekt yoğunluğu çarpanı
        #   fx_kind      efekt türü (effects.KIND_NAMES indeksi: yaprak / yağmur / kar / ateşböceği)
        self.fx = Effects(self.screen_w, self.screen_h)
        self.sh = Shadows()   # GL bağlamı hazır; kullanılamıyorsa available=False
        self.reset_view()
        self._view_path = None
        self._view_backup = None    # oyun sırasında kullanıcının kendi görünümü (begin_game_view)
        self.firefly_visible = False    # oyundaki hedef son çizilen karede görünüyor muydu
        if model_path:
            self.load_model(model_path)

    def load_model(self, model_path):
        """Modeli yükler; varsa önceki modelin görünümünü kaydedip GPU kaynaklarını bırakır.
        model_path=None: modelsiz moda (tel kafes oda + küp) döner."""
        self.save_view()
        self.end_game_view()
        self.unload_model()
        self.reset_view()
        if model_path is None:
            self.show_room = True
            return
        parts = load_model(model_path)
        lo, hi = model_bounds(parts)
        self.env = find_environment(model_path)
        self._center = np.asarray(self.env.anchor) if self.env else (lo + hi) / 2.0
        self._half_depth = float(hi[2] - lo[2]) / 2.0
        self._ext = [max(float(e), 1e-9) for e in (hi - lo)]
        self._diag = float(np.linalg.norm(hi - lo))
        self._update_scales()
        self.model_list, self._textures = _compile_model(parts)
        self.model_path = model_path
        self._view_path = os.path.splitext(model_path)[0] + ".view.json"
        self.reset_view()       # mekân sahnesinin kendi başlangıç ayarları olabilir
        self._load_view()
        self.show_room = False  # model varken tel kafes çizgiler gizli (L ile açılır)

    def set_screen(self, width_cm, height_cm):
        """Fiziksel ekran boyutunu ayarlar (cm); oda çizgileri, model ölçeği ve frustum buna uyar."""
        self.screen_w, self.screen_h = float(width_cm), float(height_cm)
        self.fx.set_screen(self.screen_w, self.screen_h)
        self._update_scales()

    def _update_scales(self):
        if self._ext is None:
            return
        ex, ey = self._ext[0], self._ext[1]
        self._fit_scale = min(self.screen_w / ex, self.screen_h / ey)
        self._cover_scale = max(self.screen_w / ex, self.screen_h / ey)

    def unload_model(self):
        if self.model_list is not None:
            glDeleteLists(self.model_list, 1)
        if self._textures:
            glDeleteTextures(self._textures)
        self.model_list, self._textures = None, []
        self.model_path = self._view_path = None
        self._ext = None
        self.env = None
        self.sh.key = None

    def _current_view(self):
        return {k: getattr(self, k) for k in VIEW_DEFAULTS}

    def _apply_view(self, values):
        for k, v in values.items():
            setattr(self, k, v)
        self.sync_effects()

    def reset_view(self):
        self._apply_view({**VIEW_DEFAULTS, **(self.env.view if self.env else {})})

    def sync_effects(self):
        """Efekt yoğunluğu ayarını Effects nesnesine uygular (görünüm yüklenince/değişince çağrılır)."""
        if hasattr(self, "fx"):
            self.fx.set_density(self.fx_density)
            self.fx.set_kind(self.fx_kind)

    def _load_view(self):
        self._apply_view(load_view(self._view_path, len(KIND_NAMES), len(LOOKS)))

    def save_view(self):
        """Model görünüm ayarlarını <model>.view.json dosyasına yazar (bir dahaki açılışta yüklenir)."""
        if self._view_path is None:
            return
        # Oyun açıkken ekrandaki görünüm geçicidir: dosyaya kullanıcının kendi görünümü yazılır
        save_view(self._view_path, self._view_backup or self._current_view())

    def begin_game_view(self, view):
        """Kullanıcının görünümünü saklar ve oyunun sabit görünümüne geçer."""
        self._view_backup = self._current_view()
        self._apply_view(view)

    def end_game_view(self):
        """Oyun görünümünden çıkar, kullanıcınınkini geri yükler (oyun yoksa bir şey yapmaz)."""
        if self._view_backup is None:
            return
        self._apply_view(self._view_backup)
        self._view_backup = None

    def resize(self, size):
        self.size = size
        glViewport(0, 0, *size)

    @property
    def in_room(self):
        """Duvarlı oda çiziliyor mu (mekân sahnelerinde oda olmaz)."""
        return self.room and self.env is None

    @property
    def room_depth(self):
        return self.screen_w * ROOM_DEPTH_RATIO

    def game_stage(self):
        """Kaçma oyununun alanı: (ekran genişliği, yüksekliği, derinlik, duvarlı oda mı), cm (bkz. DodgeGame)."""
        if self.model_list is None:      # tel kafes oda
            return self.screen_w, self.screen_h, ROOM_DEPTH_CM, True
        return self.screen_w, self.screen_h, self.room_depth if self.in_room else OPEN_STAGE_DEPTH_CM, self.in_room

    def _scale(self):
        """Model birimlerinden cm'ye ölçek (görünüm ayarlarına göre)."""
        if self.env:
            return self.env.cm_per_unit * self.model_scale * screen_factor(self.screen_w)
        if self.room:   # odanın içine sığdır
            ex, ey, ez = self._ext
            base = ROOM_FILL * min(self.screen_w / ex, self.screen_h / ey, self.room_depth / ez)
        else:
            base = self._cover_scale if self.cover else self._fit_scale
        return base * self.model_scale

    def _model_center(self, s):
        """Model merkezinin konumu (cm).
        Mekân sahnesi: "merkez", yerleşimde seçilen noktadır ve ekranın ortasında durur.
        Oda modu: odanın ortasında, tabanı zeminde.
        popout: merkez ekran düzleminde (z=0'daki noktalar baş oynayınca ekranda yerinde durur; çok derin
        modellerde ön yüz MAX_POPOUT_CM ile sınırlanır). Diğer durumda tüm model camın arkasındadır."""
        if self.env:
            return 0.0, 0.0, self.depth
        half = self._half_depth * s
        if self.room:
            return 0.0, -self.screen_h / 2.0 + self._ext[1] * s / 2.0, -self.room_depth / 2.0 + self.depth
        if self.popout:
            return 0.0, 0.0, min(half, MAX_POPOUT_CM) - half + self.depth
        return 0.0, 0.0, -MODEL_GAP_CM - half + self.depth

    def _room_walls(self):
        """Kutu odanın 5 duvarı (arka, sol, sağ, zemin, tavan); ekran boyutu değişince yeniden derlenir.
        Her duvar ızgaraya bölünür ve kenarlara doğru hafifçe karartılır (köşe gölgesi izlenimi)."""
        key = (self.screen_w, self.screen_h, self.room_depth)
        if getattr(self, "_room_key", None) != key:
            if getattr(self, "_room_list", None) is not None:
                glDeleteLists(self._room_list, 1)
            hw, hh, d = self.screen_w / 2.0, self.screen_h / 2.0, self.room_depth
            # (köşe, u ekseni, v ekseni, içe bakan normal)
            walls = (
                ((-hw, -hh, -d), (2 * hw, 0, 0), (0, 2 * hh, 0), (0, 0, 1)),     # arka
                ((-hw, -hh, 0), (0, 0, -d), (0, 2 * hh, 0), (1, 0, 0)),          # sol
                ((hw, -hh, -d), (0, 0, d), (0, 2 * hh, 0), (-1, 0, 0)),          # sağ
                ((-hw, -hh, 0), (2 * hw, 0, 0), (0, 0, -d), (0, 1, 0)),          # zemin
                ((-hw, hh, -d), (2 * hw, 0, 0), (0, 0, d), (0, -1, 0)),          # tavan
            )
            n = ROOM_GRID

            def vertex(o, a, b, u, v):
                edge = min(u, 1 - u, v, 1 - v) / 0.3
                t = min(max(edge, 0.0), 1.0)
                shade = 0.72 + 0.28 * t * t * (3 - 2 * t)
                glColor4f(*(c * shade for c in ROOM_WALL_COLOR), 1.0)
                glVertex3f(*(o[i] + a[i] * u + b[i] * v for i in range(3)))

            self._room_list = glGenLists(1)
            glNewList(self._room_list, GL_COMPILE)
            glBegin(GL_TRIANGLES)
            for o, a, b, normal in walls:
                glNormal3f(*normal)
                for i in range(n):
                    for j in range(n):
                        u0, u1, v0, v1 = i / n, (i + 1) / n, j / n, (j + 1) / n
                        for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v0), (u1, v1), (u0, v1)):
                            vertex(o, a, b, u, v)
            glEnd()
            glBegin(GL_LINES)                      # derinlik ipucu: duvarlarda ince ızgara çizgileri
            glColor4f(*(c * ROOM_LINE_SHADE for c in ROOM_WALL_COLOR), 1.0)
            for (o, a, b, normal) in walls:
                glNormal3f(*normal)
                for p0, p1 in wall_segments(o, a, b, normal):
                    glVertex3f(*p0)
                    glVertex3f(*p1)
            glEnd()
            glEndList()
            self._room_key = key
        return self._room_list

    def _draw_room_walls(self):
        """Duvarları ışıklı geçişte çizer (gölge shader'ı açıksa modelin gölgesi zemine/duvara düşer)."""
        if not hasattr(self, "_white_tex"):
            self._white_tex = glGenTextures(1)
            glBindTexture(GL_TEXTURE_2D, self._white_tex)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, b"\xff\xff\xff\xff")
        glEnable(GL_TEXTURE_2D)                     # gölge shader'ı her zaman doku okur -> 1x1 beyaz
        glBindTexture(GL_TEXTURE_2D, self._white_tex)
        glCallList(self._room_walls())
        glDisable(GL_TEXTURE_2D)

    def _model_geometry(self, s):
        """Modeli dönüşümleriyle çizer (ana geçiş ve gölge haritası geçişi aynı yolu kullanır)."""
        glPushMatrix()
        glTranslatef(*self._model_center(s))
        glRotatef(self.pitch, 1.0, 0.0, 0.0)
        glRotatef(self.yaw + (self.env.yaw if self.env else 0.0), 0.0, 1.0, 0.0)
        glScalef(s, s, s)
        glTranslatef(*(-self._center))
        glCallList(self.model_list)
        glPopMatrix()

    def _bake_shadows_if_needed(self, s):
        """Gölge haritası yalnızca model/görünüm değişince yeniden hesaplanır (ışık ve sahne sabit)."""
        key = (self.model_path, self.model_list, round(s, 6), round(self.depth, 3), self.yaw, self.pitch,
               self.popout, self.room, self.screen_w, self.screen_h)
        if not self.sh.needs_bake(key):
            return
        center = self._model_center(s)
        radius = 0.5 * self._diag * s            # dönmeye karşı değişmeyen kapsayıcı küre
        if self.env:
            k = screen_factor(self.screen_w)
            center, radius = tuple(c * k for c in self.env.shadow_center), self.env.shadow_radius * k
        light_dir = np.asarray(KEY_LIGHT_DIR, dtype=float)
        glMatrixMode(GL_MODELVIEW)
        self.sh.bake(key, center, radius, light_dir, lambda: self._model_geometry(s),
                     tuple(int(v) for v in glGetIntegerv(GL_VIEWPORT)))

    def _draw_model(self, eye=(0.0, 0.0, 60.0), light=1.0):
        eye_z = eye[2]
        s = self._scale()
        use_shadows = self.shadows and self.sh.available
        if use_shadows:
            self._bake_shadows_if_needed(s)          # matrisleri/viewport'u geri yükler; diğer durumlardan önce
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_NORMALIZE)
        glEnable(GL_COLOR_MATERIAL)
        glLightModeli(GL_LIGHT_MODEL_TWO_SIDE, GL_TRUE)   # yaprak/çimen gibi tek yüzlü düzlemler
        glEnable(GL_ALPHA_TEST)                          # dokudaki saydam pikselleri at
        glAlphaFunc(GL_GREATER, 0.4)
        # Işıklar dünyaya sabit (kamera ötelemesinden sonra, model dönüşümünden önce çağrılır)
        look = LOOKS[self.look % len(LOOKS)]
        if self.env:
            light *= self.env.exposure
        ambient, key, fill = ((*(c * light for c in look[k]), 1.0) for k in ("ambient", "key", "fill"))
        glLightModelfv(GL_LIGHT_MODEL_AMBIENT, ambient)
        glLightfv(GL_LIGHT0, GL_POSITION, (*KEY_LIGHT_DIR, 0.0))
        glLightfv(GL_LIGHT0, GL_DIFFUSE, key)
        glLightfv(GL_LIGHT0, GL_AMBIENT, (0.0, 0.0, 0.0, 1.0))
        glLightfv(GL_LIGHT0, GL_SPECULAR, (0.0, 0.0, 0.0, 1.0))
        glEnable(GL_LIGHT1)
        glLightfv(GL_LIGHT1, GL_POSITION, (*FILL_LIGHT_DIR, 0.0))
        glLightfv(GL_LIGHT1, GL_DIFFUSE, fill)
        glLightfv(GL_LIGHT1, GL_AMBIENT, (0.0, 0.0, 0.0, 1.0))
        glLightfv(GL_LIGHT1, GL_SPECULAR, (0.0, 0.0, 0.0, 1.0))
        # odada derinliği duvarlar verir; sis duvarları karartır
        fog_on = self.env is not None or (look["fog"] > 0.0 and not self.room)
        if self.env:                                    # sis hep açık: ormanın bittiği yeri gizler
            start, end = fog_range(self.env, eye_z, self.model_scale * screen_factor(self.screen_w))
            glEnable(GL_FOG)
            glFogi(GL_FOG_MODE, GL_LINEAR)
            glFogfv(GL_FOG_COLOR, (*self.env.horizon, 1.0))
            glFogf(GL_FOG_START, start)
            glFogf(GL_FOG_END, end)
        elif fog_on:
            # Sis mesafesi göz uzayında düzlemsel: gözden modelin en yakın ve en uzak noktasına kadar
            near_d = eye_z - (self._model_center(s)[2] + self._half_depth * s)
            span = max(2.0 * self._half_depth * s, 1.0)
            glEnable(GL_FOG)
            glFogi(GL_FOG_MODE, GL_LINEAR)
            glFogfv(GL_FOG_COLOR, (*FOG_COLOR, 1.0))
            glFogf(GL_FOG_START, max(near_d, 0.0))
            glFogf(GL_FOG_END, max(near_d, 0.0) + span / look["fog"])

        # popout kapalıyken ekran camının önünde kalan her şey kesilir (gerçek pencere gibi): z <= 0
        # tutulur. Düzlem şu anki (dünya) koordinatlarında tanımlanır.
        if self.env or self.room or not self.popout:
            glClipPlane(GL_CLIP_PLANE0, (0.0, 0.0, -1.0, self.env.clip_cm if self.env else 0.0))
            glEnable(GL_CLIP_PLANE0)
        if self.env:
            glDisable(GL_BLEND)       # yarı saydam yaprak kenarları gökyüzüyle karışıp açık hale bırakıyor

        if use_shadows:
            self.sh.begin_main_pass(eye, fog_on, look["shadow"], clamp_light=self.env is not None)
        if self.in_room:
            self._draw_room_walls()
        self._model_geometry(s)
        if use_shadows:
            self.sh.end_main_pass()

        glEnable(GL_BLEND)
        glDisable(GL_CLIP_PLANE0)
        glDisable(GL_ALPHA_TEST)
        glDisable(GL_FOG)
        glDisable(GL_LIGHT1)
        glDisable(GL_LIGHTING)
        glDisable(GL_DEPTH_TEST)

    def _model_to_world(self, point):
        """Model birimiyle, model merkezine göre verilen noktanın (bkz. game.SPOTS) dünya konumu (cm)."""
        s = self._scale()
        return tuple(c + p * s for c, p in zip(self._model_center(s), point))

    def _is_unobstructed(self, pos, eye):
        """
        Hedefin önünde bir şey var mı: modelin yazdığı derinlik, hedefin çevresindeki küçük karede okunur
        (dokudaki yaprak boşlukları da doğru sayılır). Ateşböceği çizilmeden önce çağrılır.
        :param pos: hedefin dünya konumu (cm)
        :return: True ise hedef gözden görünüyor (ekranın dışındaysa False)
        """
        p = project_to_window(pos, eye, NEAR, FAR, self.screen_w, self.screen_h)
        if p is None:
            return False
        n = FIREFLY_PATCH_PX
        x, y = int(p[0] * self.size[0]) - n // 2, int(p[1] * self.size[1]) - n // 2
        if x < 0 or y < 0 or x + n > self.size[0] or y + n > self.size[1]:
            return False
        depth = np.frombuffer(glReadPixels(x, y, n, n, GL_DEPTH_COMPONENT, GL_FLOAT), np.float32)
        return bool(np.mean(depth > p[2]) >= 0.5)

    def _draw_firefly(self, pos, hint, progress):
        """Oyundaki hedef: engelin üstünden de sızan ipucu halesi + yalnızca görünürken seçilen böcek."""
        pos = [pos]
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        # Hale derinlik testi kapalı çizilir, yoksa engelin arkasında ipucu hiç görünmez
        self._draw_sprites(pos, 1.6, (*FIREFLY_COLOR, 0.35 * hint), soft=True)
        glEnable(GL_DEPTH_TEST)
        glDepthMask(GL_FALSE)
        self._draw_sprites(pos, 0.3 + 1.7 * progress, (*FIREFLY_COLOR, 0.8), soft=True)
        self._draw_sprites(pos, 0.2, (0.95, 1.0, 0.7, 1.0))
        glDepthMask(_GL_TRUE)
        glDisable(GL_DEPTH_TEST)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

    def _draw_balls(self, positions, radii, alphas):
        """Kaçma oyununun ateş topları (DodgeGame.sprites; uzaktan yakına sıralı)."""
        if not positions:
            return
        radii, alphas = np.asarray(radii, np.float32), np.asarray(alphas, np.float32)

        def rgba(color, strength):
            return np.column_stack((np.tile(np.float32(color), (len(alphas), 1)), alphas * strength))

        # Hale derinlik testi kapalı çizilir: top modelin arkasındayken de geldiği belli olur.
        # Toplamalı karışım kullanılmaz, açık renkli oda duvarının önünde görünmez olurdu.
        self._draw_sprites(positions, 1.9 * radii, rgba((1.0, 0.35, 0.05), 0.45), soft=True)
        glEnable(GL_DEPTH_TEST)
        glDepthMask(GL_FALSE)
        self._draw_sprites(positions, radii, rgba((1.0, 0.42, 0.06), 0.95))
        self._draw_sprites(positions, 0.9 * radii, rgba((1.0, 0.93, 0.55), 1.0), soft=True)
        glDepthMask(_GL_TRUE)
        glDisable(GL_DEPTH_TEST)

    def _draw_flash(self, strength):
        """Vurulma kızarması: ekran düzleminde, pencereyi tam kaplayan yarı saydam dörtgen."""
        x, y = self.screen_w / 2.0, self.screen_h / 2.0
        _draw_arrays(GL_QUADS, [(-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0)],
                     np.tile(np.float32((0.9, 0.05, 0.02, 0.5 * strength)), (4, 1)))

    def _draw_effects(self):
        """
        Ekranın önünde süzülen yapraklar ve sahnedeki toz. Clip düzlemi KAPALI çizilir
        (nesneler camın önüne taşabilsin). Derinlik tamponu modelden kalır -> toz model arkasında gizlenir.
        """
        n_dust, n_leaf = self.fx.counts
        glEnable(GL_DEPTH_TEST)
        self._draw_weather()
        if n_dust:
            glDepthMask(GL_FALSE)                        # yarı saydam: derinlik yazmaz
            self._draw_sprites(self.fx.dust_positions(), 0.07, (1.0, 0.95, 0.7, 0.6))
            glDepthMask(_GL_TRUE)
        if n_leaf:
            verts, colors = self.fx.leaf_quads()
            # Her elmas iki üçgen (0,1,2) + (0,2,3): eski GL_TRIANGLE_FAN çizimiyle aynı, ama tek çağrıda
            tris = verts[:, (0, 1, 2, 0, 2, 3), :].reshape(-1, 3)
            rgba = np.ones((n_leaf, 4), np.float32)
            rgba[:, :3] = colors
            _draw_arrays(GL_TRIANGLES, tris, np.repeat(rgba, 6, axis=0))
        glDisable(GL_DEPTH_TEST)

    def _sprite_texture(self, soft):
        """Yuvarlak nokta dokusu (beyaz, alfa = disk). soft=True: kenara doğru sönen ışık halesi."""
        if not hasattr(self, "_sprite_tex"):
            self._sprite_tex = {}
        if soft not in self._sprite_tex:
            n = 32
            ax = (np.arange(n) + 0.5) / n * 2 - 1
            rad = np.hypot(*np.meshgrid(ax, ax))
            alpha = np.clip(1 - rad, 0, 1) ** 2 if soft else np.clip((0.96 - rad) / 0.3, 0, 1)   # 0.96: dörtgenin kenarı tam saydam, büyük topta dikiş görünmesin
            img = np.full((n, n, 4), 255, np.uint8)
            img[:, :, 3] = (alpha * 255).astype(np.uint8)
            tex = glGenTextures(1)
            glBindTexture(GL_TEXTURE_2D, tex)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, n, n, 0, GL_RGBA, GL_UNSIGNED_BYTE, img.tobytes())
            self._sprite_tex[soft] = tex
        return self._sprite_tex[soft]

    def _draw_sprites(self, positions, radius_cm, rgba, soft=False):
        """
        Yuvarlak parçacıkları ekrana paralel dokulu dörtgenler olarak çizer (kamera hiç dönmediği için
        XY düzlemindeki dörtgen her zaman kullanıcıya bakar). Boyut cm cinsindendir -> perspektif doğal.
        GL_POINT_SMOOTH kullanılmaz: bu makinedeki sürücüde (radeonsi) yumuşak noktalar hiç çizilmiyor.
        radius_cm: tek sayı ya da parçacık başına (N,). rgba: tek renk (4,) ya da parçacık başına (N, 4).
        """
        n = len(positions)
        corners = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], np.float32)
        verts = np.repeat(np.asarray(positions, np.float32), 4, axis=0)
        radius = np.repeat(np.broadcast_to(np.asarray(radius_cm, np.float32), (n,)), 4)
        verts[:, :2] += np.tile(corners, (n, 1)) * radius[:, None]
        uvs = np.tile((corners + 1) / 2, (n, 1))
        colors = np.repeat(np.broadcast_to(np.asarray(rgba, np.float32), (n, 4)), 4, axis=0)
        glEnable(GL_TEXTURE_2D)
        glBindTexture(GL_TEXTURE_2D, self._sprite_texture(soft))
        _draw_arrays(GL_QUADS, verts, colors, uvs)
        glDisable(GL_TEXTURE_2D)

    def _draw_weather(self):
        """Yağmur / kar / ateşböcekleri (seçili türe göre; diğerleri boş döner). Yarı saydam: derinlik yazmaz."""
        rain = self.fx.rain_segments()
        snow = self.fx.snow_positions()
        flies, glow = self.fx.firefly_points()
        if not (len(rain) or len(snow) or len(flies)):
            return
        glDepthMask(GL_FALSE)
        if len(rain):
            glLineWidth(1.2)
            colors = np.empty((len(rain), 2, 4), np.float32)
            colors[:] = (0.75, 0.85, 1.0, 0.0)
            colors[:, 0, 3] = 0.55                       # baş görünür, kuyruk saydamlaşır
            _draw_arrays(GL_LINES, rain.reshape(-1, 3), colors.reshape(-1, 4))
            glLineWidth(1.8)
        if len(snow):
            self._draw_sprites(snow, 0.13, (1.0, 1.0, 1.0, 0.9))
        if len(flies):
            glBlendFunc(GL_SRC_ALPHA, GL_ONE)            # ışık: üst üste binince parlar
            rgba = np.empty((len(flies), 4), np.float32)
            rgba[:, :3] = FIREFLY_COLOR
            rgba[:, 3] = 0.55 * glow
            self._draw_sprites(flies, 0.9, rgba, soft=True)      # geniş hale
            rgba[:, 3] = glow
            self._draw_sprites(flies, 0.14, rgba)                # parlak çekirdek
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDepthMask(_GL_TRUE)

    def draw(self, eye, dt=0.0, present=True, stereo_ipd_cm=None, light=1.0, firefly=None,
             balls=None, flash=0.0):
        """
        eye: ekran merkezine göre (ex, ey, ez) cm. present=False: ekrana basmaz (grab_frame için).
        stereo_ipd_cm verilirse kırmızı-mavi 3B: sahne iki kez çizilir, sol göz (eye - ipd/2)
        yalnızca kırmızı kanala, sağ göz (eye + ipd/2) yeşil+mavi kanallara.
        light: model ışığı çarpanı (oyunda karartma). firefly: oyundaki hedef (FireflyGame.marker) ya da
        None; görünüp görünmediği firefly_visible'a yazılır.
        balls: kaçma oyununun topları (DodgeGame.sprites) ya da None. flash: vurulma kızarması 0..1.
        """
        self.angle += 25.0 * dt
        if self.model_list is not None:
            if self.shadows and self.sh.available:
                # Gölge haritası renk maskesini sıfırlar: göz geçişlerinden ÖNCE hazırlanmalı
                self._bake_shadows_if_needed(self._scale())
            if self.effects:
                self.fx.update(dt)                  # iki göz için de aynı efekt karesi

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        if stereo_ipd_cm:
            left, right = stereo_eyes(eye, stereo_ipd_cm)
            glColorMask(_GL_TRUE, GL_FALSE, GL_FALSE, _GL_TRUE)
            self._draw_scene(left, light, firefly, balls, flash, measure=False)   # görünürlük sağ gözden ölçülür
            glClear(GL_DEPTH_BUFFER_BIT)
            glColorMask(GL_FALSE, _GL_TRUE, _GL_TRUE, _GL_TRUE)
            self._draw_scene(right, light, firefly, balls, flash)
            glColorMask(_GL_TRUE, _GL_TRUE, _GL_TRUE, _GL_TRUE)
        else:
            self._draw_scene(eye, light, firefly, balls, flash)

        if present:
            pygame.display.flip()

    def _draw_scene(self, eye, light=1.0, firefly=None, balls=None, flash=0.0, measure=True):
        """Sahneyi tek bir göz konumundan çizer (temizleme ve ekrana basma draw()'da)."""
        l, r, b, t, n, f = off_axis_frustum(eye, NEAR, FAR, self.screen_w, self.screen_h)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        glFrustum(l, r, b, t, n, f)

        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glTranslatef(-eye[0], -eye[1], -eye[2])   # kamera ötelenir, DÖNMEZ

        if self.env:
            _draw_sky(self.env.horizon, self.env.sky)
        if self.show_room:
            _draw_room(self.screen_w, self.screen_h)
        if self.model_list is not None:
            self._draw_model(eye, light)
            if firefly is not None:
                point, hint, progress = firefly
                pos = self._model_to_world(point)
                if measure:
                    self.firefly_visible = self._is_unobstructed(pos, eye)
                self._draw_firefly(pos, hint, progress)
            if self.effects:
                self._draw_effects()
        else:
            glPushMatrix()
            glTranslatef(0.0, 0.0, -ROOM_DEPTH_CM * 0.5)
            glRotatef(self.angle, 0.3, 1.0, 0.0)
            _draw_cube((0.0, 0.0, 0.0), 8.0)
            glPopMatrix()
        if balls is not None:
            self._draw_balls(*balls)
        if flash > 0.0:
            self._draw_flash(flash)

    def grab_frame(self):
        """
        Son çizilen kareyi (draw(..., present=False) sonrası, flip'ten ÖNCE) okur.
        :return: (yükseklik, genişlik, 3) uint8 RGB dizisi, üstten aşağı satırlarla
        """
        w, h = self.size
        glReadBuffer(GL_BACK)
        data = glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE)
        return np.flipud(np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3))
