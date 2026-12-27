"""
Ana uygulama - Kafa Takipli Gerçek Zamanlı 3D Parallaks (Aşama 4)

Tuşlar:
  ESC / Q        Çıkış
  F              Tam ekran
  H              HUD (pencere başlığında FPS/poz) aç/kapat
  Tab            Ayar panelini aç/kapat (sağ üstteki "Ayarlar" düğmesi de açar; aşağıdaki
                 tuşların hepsi panelden fareyle de yapılabilir)
  Sol / Sağ      Odak uzaklığı çarpanı  -/+ 0.05  (derinlik/yan ölçeği)
  Aşağı / Yukarı Kamera ofseti (ekran merkezinden yukarı) -/+ 0.5 cm
  - / +          Titreme yumuşatma: daha pürüzsüz / daha hızlı tepki
  , / .          Hareket gücü -/+ 0.25 (1 = gerçek ölçü; büyüdükçe baş hareketi daha çok etki eder)
  3              Kırmızı-mavi gözlükle 3B (anaglif) aç/kapa; sol cam kırmızı
  9 / 0          İleri tahmin -/+ 10 ms (kamera + ekran gecikmesini karşılar; 0 = kapalı)
  R              Kalibrasyonu (ve model görünümünü) varsayılana döndür

  Y              "Kayıp Ateşböcekleri" oyununu başlat/bitir (yalnızca forest.glb açıkken)
  X / Z          Kaçma oyunu: rekor turu / 30 saniyelik gösteri turu; başlat/bitir (her sahnede)
  M              Sahne seçim menüsüne dön
  P              Ayarlar (ekran boyutu, kamera konumu, göz mesafesi)
  K              Mesafe kalibrasyonu (kamera varken)
  J              Gölgeleri aç/kapa (ekran kartı destekliyorsa)
  O              Işık/sis görünümü: Doğal / Yumuşak / Dramatik (Shift+O: geriye)
  E              Efektleri aç/kapa
  N              Efekt türü: Yaprak / Yağmur / Kar / Ateşböceği (Shift+N: geriye)
  [ / ]          Efekt yoğunluğu -/+ 0.25
  V              Video kaydı aç/kapa (sahne + kamera yan yana, kayitlar/ klasörüne)
  F12            Ekran görüntüsü (PNG, goruntuler/ klasörüne; panel görüntüye girmez)

Açılışta models/ klasöründeki modeller (.glb/.gltf/.obj) listelenir ve seçim istenir.
--model verilirse menü atlanır. Başka bir klasördeki .glb/.gltf/.obj dosyası pencereye sürükleyip
bırakılarak da açılabilir (menüde ya da sahne açıkken; dosya kopyalanmaz).

Model tuşları (model açıkken; ayarlar çıkışta <model>.view.json'a kaydedilir):
  PageUp/PageDn  Boyut +/- %10
  W / S          Sahneyi yaklaştır / uzaklaştır (2 cm)
  A / D          Sahneyi sola / sağa döndür (5°)
  T / G          Sahneyi üstten / alttan bakışa eğ (5°)
  U              Oda: model, ekranın arkasındaki duvarlı kutu odanın içinde durur / oda yok
  C              Ekranı doldur / ekrana sığdır
  B              Öne çıkar: sahnenin ortası ekran düzleminde (baş oynayınca yerinde durur, etrafı
                 görünür) / tümü camın arkasında (pencereden bakış)
  L              Oda çizgilerini aç/kapat
("Orman" gibi mekân sahneleri ekranı zaten kaplar: U, C ve B orada çalışmaz.)

Kamerasız test: python main.py --mouse
3B model:       python main.py --model araba.glb   (.obj / .glb / .gltf)
"""

import os
import sys
import pygame
from pygame.locals import (QUIT, KEYDOWN, VIDEORESIZE, DROPFILE, K_F12, K_ESCAPE, K_q, K_f, K_h,
                           K_LEFT, K_RIGHT, K_UP, K_DOWN, K_r, K_MINUS, K_PLUS,
                           K_EQUALS, K_KP_MINUS, K_KP_PLUS, K_l, K_c, K_PAGEUP,
                           K_PAGEDOWN, K_w, K_s, K_a, K_d, K_t, K_g, K_m, K_p, K_k, K_v, K_e, K_LEFTBRACKET, K_RIGHTBRACKET, K_o, K_j,
                           K_TAB, K_n, K_b, K_u, K_COMMA, K_PERIOD, K_9, K_0, K_3, K_y, K_x, K_z, KMOD_SHIFT, MOUSEBUTTONDOWN, MOUSEWHEEL)

from cvision.paths import MODELS_DIR, ROOT
from cvision.tracking.head_tracker import HeadTracker
from cvision.tracking.tracker_thread import TrackerThread
import time

from cvision.tracking.signal_filter import PoseNormalizer, MotionFilter, OutlierGate, decay_toward, blend
from cvision.scene.off_axis import head_to_eye_cm, amplify_eye
from cvision.settings import Settings, nearest_aspect_index, ASPECT_PRESETS
from cvision.scene.renderer import Renderer, LOOKS
from cvision.scene.effects import KIND_NAMES
from cvision.ui.menu import Menu, find_models, NO_MODEL, SETTINGS_ITEM, CALIBRATION_ITEM
from cvision.ui.calibration import run_calibration
from cvision.output.recorder import Recorder
from cvision.ui.panel import Panel, Row, Notice
from cvision.scene.model_loader import is_supported_model, unsupported_message
from cvision.output.screenshot import save_screenshot
from cvision.game import FireflyGame, GAME_VIEW, STORY, is_game_model
from cvision.dodge import DodgeGame, RECORD, SHOW, HIT, NEAR_MISS, status_text, end_text
from cvision.output import sound

FRAME_W, FRAME_H = 640, 480
# Filtre hafızası (sn), bileşen başına (x_n, y_n, z_cm); büyük = daha pürüzsüz, daha gecikmeli.
# Gerçek kamera ölçümüyle seçildi (dururken ~0.09 piksel, Z ~0.1 cm gürültü): eski One Euro filtresi
# hızı fazla kestirip hareket ederken görüntüyü her karede ~2 piksel titretiyordu.
FILTER_TAU_S = (0.04, 0.04, 0.15)
SHOW_TAU_S = 0.02                     # çizilen konumun son yumuşatması; gecikmesi ileri tahmine eklenir
PREDICT_HORIZON_S = 0.1               # ölçümden en fazla bu kadar ileri tahmin; ölçümler ~30-65 ms yaşında
                                      # gelir, daha kısa ufuk görüntüyü ölçümler arasında durdurup titretir
PREDICT_FADE_S = 0.15                 # ölçüm gecikirse tahmin bu zaman sabitiyle söner
PREDICT_AXES = (0, 1)                 # yalnızca X/Y tahmin edilir; Z gürültülü olduğu için hariç
NEUTRAL_Z_CM = 60.0
FACE_LOST_TIMEOUT_S = 1.0     # bu süreden sonra merkeze dönüş başlar
RETURN_TAU_S = 0.55           # merkeze dönüş zaman sabiti (kare hızından bağımsız)
REACQUIRE_BLEND_S = 0.25      # yüz geri gelince eski konumdan yenisine yumuşak geçiş süresi
GAME_STALE_S = 0.3            # ölçüm bundan eskiyse oyun bekler (donmuş konumla böcek yakalanmasın)
CAMERA_ERROR_S = 8.0          # kamera hatası mesajının ekranda kalma süresi
STORY_S = 8.0                 # hikâye cümlesinin ve oyun sonucunun ekranda kalma süresi
# Oyunda kilitli tuşlar: görünüm değişirse saklanma yerleri bozulur
GAME_LOCKED_KEYS = (K_e, K_j, K_n, K_o, K_LEFTBRACKET, K_RIGHTBRACKET, K_l, K_c, K_b, K_u, K_w, K_s, K_a, K_d,
                    K_t, K_g, K_PAGEUP, K_PAGEDOWN, K_r)
FRAMING_KEYS = (K_u, K_b, K_c)   # oda / öne çıkar / ekranı doldur: mekân sahnelerinde anlamsız
HUD_INTERVAL_S = 0.25         # pencere başlığındaki FPS/poz bilgisi bu aralıkla yenilenir


def main():
    use_mouse = "--mouse" in sys.argv
    model_path = None
    if "--model" in sys.argv:
        i = sys.argv.index("--model")
        if i + 1 >= len(sys.argv):
            sys.exit("Kullanım: python main.py --model dosya.glb")
        model_path = sys.argv[i + 1]
        if not os.path.exists(model_path):   # yalnızca ad verilmişse models/ klasöründe ara
            model_path = os.path.join(MODELS_DIR, model_path)
    renderer = Renderer()
    menu = Menu(renderer)
    notice = Notice()   # ekranın altında kısa süreli mesaj
    score_text = Notice(top=True)   # kaçma oyununda puan ve can/süre
    sounds = sound.Sounds()
    game = None         # açık ateşböceği oyunu (FireflyGame) ya da None
    dodge = None        # açık kaçma oyunu (DodgeGame) ya da None
    try:   # ayar dosyası yokken en-boy oranı için masaüstü çözünürlüğünü kullan
        dw, dh = pygame.display.get_desktop_sizes()[0]
        default_aspect = ASPECT_PRESETS[nearest_aspect_index(dw / dh)][1]
    except Exception:
        default_aspect = 16 / 9
    settings, settings_existed = Settings.load(default_aspect=default_aspect)
    renderer.set_screen(*settings.screen_cm())
    models = find_models(MODELS_DIR, ROOT)   # kök: models/ klasöründen önce konmuş dosyalar da görünsün

    # Kamera menüden ÖNCE başlar: ısınır ve kalibrasyon ekranı hemen canlı görüntü verir.
    tracker = None
    camera_error = None   # sahne açılınca gösterilir (menü mesaj çizmez)
    if not use_mouse:
        tracker = TrackerThread(HeadTracker(width=FRAME_W, height=FRAME_H, real_ipd_cm=settings.ipd_cm))
        tracker.tracker.focal_length_px = FRAME_W * settings.focal_mult
        try:
            tracker.start()
        except RuntimeError as exc:
            print(f"[HATA] {exc} Fareyle devam ediliyor.")
            camera_error = "Kamera açılamadı, fareyle devam ediliyor"
            tracker.stop()
            tracker, use_mouse = None, True
    menu_items = models + [NO_MODEL] + ([] if use_mouse else [CALIBRATION_ITEM]) + [SETTINGS_ITEM]

    def calibrate():
        """Kalibrasyon ekranı; sonucu takipçiye uygular. :return: False ise çıkış istendi."""
        ok = run_calibration(menu, tracker, settings, FRAME_W)
        tracker.tracker.focal_length_px = FRAME_W * settings.focal_mult
        return ok

    def quit_early():
        if tracker:
            tracker.stop()
        pygame.quit()

    def open_settings():
        """Ayarlar ekranını açar, kaydeder ve uygular. :return: False ise çıkış istendi."""
        ok = menu.edit_settings(settings)
        settings.save()
        renderer.set_screen(*settings.screen_cm())
        if tracker:
            tracker.tracker.real_ipd_cm = settings.ipd_cm
        return ok

    def end_dodge():
        """Kaçma oyununu kapatır (yoksa bir şey yapmaz), sonucu gösterir ve yeni rekoru kaydeder."""
        nonlocal dodge
        if dodge is None:
            return
        ended, dodge = dodge, None
        record = ended.mode is RECORD and ended.score > settings.dodge_best
        notice.show(end_text(ended, settings.dodge_best), time.monotonic(), duration=STORY_S)
        if record:
            settings.dodge_best = float(ended.score)
            try:
                settings.save()
            except OSError as exc:
                print("[HATA] Rekor kaydedilemedi:", exc)

    def before_screen():
        """Ana döngüyü bekleten bir ekran (menü, ayarlar, kalibrasyon, yükleme) açılmadan önce çağrılır."""
        sounds.wind(False)
        if dodge:
            dodge.clear_air()   # dönüşte havada kalmış top vurmasın

    def load_or_warn(path):
        """Modeli yükler; dosya bozuksa çökmeden modelsiz moda döner ve ekranda uyarı gösterir."""
        nonlocal game
        game = None    # load_model oyun görünümünü de kapatır
        end_dodge()
        try:
            renderer.load_model(path)
        except Exception as exc:
            print(f"[HATA] Model yüklenemedi: {path}: {exc}")
            renderer.load_model(None)
            notice.show(f"Model yüklenemedi: {os.path.basename(path)}", time.monotonic(), error=True)

    def pick_and_load(current):
        """Menüyü gösterir, seçilen modeli yükler. :return: False ise çıkış istendi."""
        start = menu_items.index(current) if current in menu_items else 0
        while True:
            choice = menu.choose(menu_items, start)
            if choice is False:
                return False
            if choice == SETTINGS_ITEM:
                if not open_settings():
                    return False
                start = menu_items.index(SETTINGS_ITEM)
                continue
            if choice == CALIBRATION_ITEM:
                if not calibrate():
                    return False
                start = menu_items.index(CALIBRATION_ITEM)
                continue
            break
        if choice is not NO_MODEL:
            menu.show_loading(choice)
        load_or_warn(choice)
        return True

    if model_path is not None:
        load_or_warn(model_path)
    else:
        # İlk açılışta (ayar dosyası yok) ekran boyutunu soruyoruz
        if not settings_existed and not (open_settings() and menu.show_guide(tracker is not None)):
            quit_early()
            return
        if models:
            menu.prepare_previews(menu_items)
            if not pick_and_load(None):
                quit_early()
                return
    clock = pygame.time.Clock()
    filt = MotionFilter(FILTER_TAU_S)
    shown = None          # son çizilen (x_n, y_n, z): filtre çıktısının yumuşatılmış hali
    gate = OutlierGate()
    smooth = 1.0          # +/- ile değişen yumuşatma çarpanı (filtre hafızasıyla çarpılır)
    last_seq = -1
    last_ok_t = float("-inf")   # son kabul edilen ölçümün zamanı
    lost = True                 # yüz kayıp mı (merkeze dönüş sürüyor)
    blend_from, blend_t0 = None, 0.0   # yüz geri gelince yumuşak geçişin başlangıcı
    lat_ms, meas_hz = 0.0, 0.0  # HUD: ölçüm yaşı (yakalama -> filtre) ve saniyedeki ölçüm sayısı
    meas_count, meas_t0 = 0, time.monotonic()
    normalizer = PoseNormalizer(FRAME_W, FRAME_H)

    focal_mult = settings.focal_mult
    cam_offset = settings.cam_offset_y_cm()
    gain = settings.parallax_gain    # baş hareketi çarpanı (çıkışta settings.json'a yazılır)
    hud = True
    caption_t = float("-inf")   # başlık son güncellenme zamanı (her karede değil, HUD_INTERVAL_S'de bir)

    recorder = Recorder()
    last_saved = None     # son kaydedilen video yolu (başlıkta gösterilir)
    eye = (0.0, cam_offset, NEUTRAL_Z_CM)
    head = eye            # başın gerçek konumu; eye bunun hareket gücüyle büyütülmüş halidir
    shot_requested = False   # F12: kare bir sonraki çizimde, panel çizilmeden önce kaydedilir

    # Ayar paneli: her satır ilgili klavye tuşunu "basar", böylece tuşlarla tek bir kod yolu paylaşılır.
    def press(plus, minus=None, minus_mod=0):
        def change(direction):
            key, mod = (plus, 0) if direction > 0 or minus is None else (minus, minus_mod)
            pygame.event.post(pygame.event.Event(KEYDOWN, key=key, mod=mod, unicode=""))
        return change

    has_model = lambda: renderer.model_list is not None
    is_object = lambda: has_model() and renderer.env is None   # mekân sahnelerinde çerçeveleme ayarları kapalı

    def row(label, kind, keys, value=None, enabled=None):
        """keys: press() argümanları. Oyunda kilitli bir tuşa bağlı satır, oyun sürerken soluk çizilir."""
        return Row(label, kind, press(*keys), value,
                   lambda: not (game and keys[0] in GAME_LOCKED_KEYS) and (enabled is None or enabled()))

    panel = Panel([
        row("Oyun: Kayıp Ateşböcekleri", "toggle", (K_y,), lambda: game is not None,
            lambda: is_game_model(renderer.model_path) and dodge is None),
        row("Oyun: Kaçma (rekor)", "toggle", (K_x,), lambda: dodge is not None and dodge.mode is RECORD,
            lambda: game is None),
        row("Oyun: Kaçma (30 sn gösteri)", "toggle", (K_z,), lambda: dodge is not None and dodge.mode is SHOW,
            lambda: game is None),
        row("Işık görünümü", "step", (K_o, K_o, KMOD_SHIFT), lambda: LOOKS[renderer.look]["name"], has_model),
        row("Gölgeler", "toggle", (K_j,), lambda: renderer.shadows,
            lambda: has_model() and renderer.sh.available),
        row("Efektler", "toggle", (K_e,), lambda: renderer.effects, has_model),
        row("Efekt türü", "step", (K_n, K_n, KMOD_SHIFT), lambda: KIND_NAMES[renderer.fx_kind], has_model),
        row("Efekt yoğunluğu", "step", (K_RIGHTBRACKET, K_LEFTBRACKET),
            lambda: f"{renderer.fx_density:.2f}", has_model),
        row("Oda (duvarlı kutu)", "toggle", (K_u,), lambda: renderer.room, is_object),
        row("Öne çıkar (etrafına bak)", "toggle", (K_b,), lambda: renderer.popout,
            lambda: is_object() and not renderer.room),
        row("Ekranı doldur", "toggle", (K_c,), lambda: renderer.cover,
            lambda: is_object() and not renderer.room),
        row("Boyut", "step", (K_PAGEUP, K_PAGEDOWN), lambda: f"%{renderer.model_scale * 100:.0f}", has_model),
        row("Yakınlık", "step", (K_w, K_s), lambda: f"{renderer.depth:+.0f} cm", has_model),
        row("Döndürme", "step", (K_d, K_a), lambda: f"{renderer.yaw:+.0f}°", has_model),
        row("Eğim", "step", (K_t, K_g), lambda: f"{renderer.pitch:+.0f}°", has_model),
        row("Oda çizgileri", "toggle", (K_l,), lambda: renderer.show_room),
        row("Hareket gücü", "step", (K_PERIOD, K_COMMA), lambda: f"{gain:.2f} kat"),
        row("3B gözlük (kırmızı-mavi)", "toggle", (K_3,), lambda: settings.stereo >= 0.5),
        row("İleri tahmin", "step", (K_0, K_9), lambda: f"{settings.predict_lead_ms:.0f} ms"),
        row("Yumuşatma", "step", (K_MINUS, K_PLUS), lambda: f"{smooth:.2f}"),
        row("Odak çarpanı", "step", (K_RIGHT, K_LEFT), lambda: f"{focal_mult:.2f}"),
        row("Kamera yüksekliği", "step", (K_UP, K_DOWN), lambda: f"{cam_offset:.1f} cm"),
        row("Video kaydı", "toggle", (K_v,), lambda: recorder.active),
        row("Ekran görüntüsü (F12)", "action", (K_F12,)),
        row("Sahne menüsü", "action", (K_m,)),
        row("Ekran ve göz ayarları", "action", (K_p,)),
    ] + ([row("Mesafe kalibrasyonu", "action", (K_k,), enabled=lambda: tracker is not None)] if tracker else []) + [
        row("Varsayılana dön", "action", (K_r,)),
    ])
    if camera_error:
        now = time.monotonic()
        model_error = notice.text(now)   # --model de açılamadıysa iki mesaj birlikte görünsün
        notice.show(f"{camera_error} | {model_error}" if model_error else camera_error,
                    now, error=True, duration=CAMERA_ERROR_S)
    running = True
    try:
        while running:
            dt = clock.tick(60) / 1000.0
            for e in pygame.event.get():
                if e.type == QUIT:
                    running = False
                elif e.type == VIDEORESIZE:
                    renderer.resize((e.w, e.h))
                elif e.type == DROPFILE:
                    # Sürükle-bırak: dosya kopyalanmadan bulunduğu yerden açılır
                    if is_supported_model(e.file):
                        before_screen()
                        menu.show_loading(e.file)
                        load_or_warn(e.file)
                        clock.tick()   # yükleme süresi dt'ye eklenmesin
                    else:
                        notice.show(unsupported_message(e.file), time.monotonic(), error=True)
                elif e.type == MOUSEBUTTONDOWN and e.button == 1:
                    panel.click(e.pos, renderer.size)
                elif e.type == MOUSEWHEEL:
                    panel.wheel(pygame.mouse.get_pos(), renderer.size, e.y)
                elif e.type == KEYDOWN:
                    k = e.key
                    if k in (K_ESCAPE, K_q): running = False
                    elif game and k in GAME_LOCKED_KEYS:
                        notice.show("Oyun sırasında görünüm kilitli (Y: oyundan çık)", time.monotonic())
                    elif renderer.env and k in FRAMING_KEYS:
                        notice.show("Bu sahne zaten ekranın tamamını kaplıyor", time.monotonic())
                    elif k == K_y:
                        if game:
                            game = None
                            renderer.end_game_view()
                            notice.show("Oyun kapandı", time.monotonic())
                        elif dodge:
                            notice.show("Önce kaçma oyununu bitir (X ya da Z)", time.monotonic())
                        elif is_game_model(renderer.model_path):
                            game = FireflyGame()
                            renderer.begin_game_view(GAME_VIEW)
                            notice.show(STORY[0], time.monotonic(), duration=STORY_S)
                        else:
                            notice.show("Oyun için önce \"Forest\" sahnesini aç", time.monotonic())
                    elif k in (K_x, K_z):
                        mode = RECORD if k == K_x else SHOW
                        if game:
                            notice.show("Önce ateşböceği oyununu bitir (Y)", time.monotonic())
                        elif dodge and dodge.mode is mode:
                            end_dodge()
                        else:
                            end_dodge()     # öbür tur açıksa sonucu kaydedilir
                            dodge = DodgeGame(mode)
                            notice.show(mode.intro, time.monotonic())
                    elif k == K_TAB: panel.open = not panel.open
                    elif k == K_f: pygame.display.toggle_fullscreen()
                    elif k == K_h: hud = not hud
                    elif k == K_F12: shot_requested = True
                    elif k == K_RIGHT: focal_mult += 0.05
                    elif k == K_LEFT: focal_mult = max(0.2, focal_mult - 0.05)
                    elif k == K_UP: cam_offset += 0.5
                    elif k == K_DOWN: cam_offset -= 0.5
                    elif k in (K_PLUS, K_EQUALS, K_KP_PLUS):
                        smooth = max(0.25, smooth / 1.25)   # daha hızlı tepki
                    elif k in (K_MINUS, K_KP_MINUS):
                        smooth = min(8.0, smooth * 1.25)    # daha pürüzsüz
                    elif k == K_PERIOD: gain = min(6.0, gain + 0.25)
                    elif k == K_COMMA: gain = max(0.5, gain - 0.25)
                    elif k == K_3: settings.stereo = 0.0 if settings.stereo >= 0.5 else 1.0
                    elif k == K_0: settings.predict_lead_ms = min(100.0, settings.predict_lead_ms + 10.0)
                    elif k == K_9: settings.predict_lead_ms = max(0.0, settings.predict_lead_ms - 10.0)
                    elif k == K_p:
                        before_screen()
                        if not open_settings():
                            running = False
                        cam_offset = settings.cam_offset_y_cm()
                        if tracker:
                            tracker.tracker.real_ipd_cm = settings.ipd_cm
                        clock.tick()
                    elif k == K_e: renderer.effects = not renderer.effects
                    elif k == K_j: renderer.shadows = not renderer.shadows
                    elif k == K_n:
                        renderer.fx_kind = (renderer.fx_kind + (-1 if e.mod & KMOD_SHIFT else 1)) % len(KIND_NAMES)
                        renderer.sync_effects()
                    elif k == K_o: renderer.look = (renderer.look + (-1 if e.mod & KMOD_SHIFT else 1)) % len(LOOKS)
                    elif k in (K_LEFTBRACKET, K_RIGHTBRACKET):
                        renderer.fx_density = min(3.0, max(0.0, renderer.fx_density + (0.25 if k == K_RIGHTBRACKET else -0.25)))
                        renderer.sync_effects()
                    elif k == K_v:
                        if recorder.active:
                            last_saved = recorder.stop()
                            print(f"[KAYIT] Kaydedildi: {last_saved}  "
                                  f"({recorder.written / 30:.1f} sn, {recorder.dropped} kare atlandı)")
                        else:
                            print("[KAYIT] Başladı:", recorder.start())
                            last_saved = None
                    elif k == K_k and tracker:
                        before_screen()
                        if not calibrate():
                            running = False
                        focal_mult = settings.focal_mult
                        clock.tick()
                    elif k == K_m:
                        before_screen()
                        if not pick_and_load(renderer.model_path):
                            running = False
                        clock.tick()   # menüde geçen süre dt'ye eklenmesin
                    elif k == K_l: renderer.show_room = not renderer.show_room
                    elif k == K_c: renderer.cover = not renderer.cover
                    elif k == K_b: renderer.popout = not renderer.popout
                    elif k == K_u: renderer.room = not renderer.room
                    elif k == K_w: renderer.depth += 2.0
                    elif k == K_s: renderer.depth -= 2.0
                    elif k == K_a: renderer.yaw -= 5.0
                    elif k == K_d: renderer.yaw += 5.0
                    elif k == K_t: renderer.pitch += 5.0
                    elif k == K_g: renderer.pitch -= 5.0
                    elif k == K_PAGEUP: renderer.model_scale *= 1.1
                    elif k == K_PAGEDOWN: renderer.model_scale /= 1.1
                    elif k == K_r:
                        focal_mult, cam_offset = settings.focal_mult, settings.cam_offset_y_cm()
                        smooth = 1.0
                        gain = Settings().parallax_gain
                        settings.predict_lead_ms = Settings().predict_lead_ms
                        renderer.reset_view()

            focal_px = FRAME_W * focal_mult
            status = "takip"
            filt.tau = [c * smooth for c in FILTER_TAU_S]

            if tracker and tracker.failed:   # kamera koptu: kapanmak yerine fare moduna geç
                print("[HATA] Kameradan görüntü alınamıyor. Fareyle devam ediliyor.")
                notice.show("Kameradan görüntü alınamıyor, fareyle devam ediliyor", time.monotonic(),
                            error=True, duration=CAMERA_ERROR_S)
                tracker.stop()
                tracker, use_mouse = None, True
                menu_items.remove(CALIBRATION_ITEM)
                filt.reset()   # baştan fareye geçiş hız sanılmasın
                if dodge:
                    dodge.clear_air()   # baş farenin yerine sıçrar: havadaki top haksız vurmasın
            eye_gain = 1.0 if use_mouse else gain    # fare zaten tüm aralığı gezer

            if use_mouse:
                mx, my = pygame.mouse.get_pos()
                w, h = renderer.size
                raw = ((mx / w) * 2 - 1, 1 - (my / h) * 2, NEUTRAL_Z_CM)
                filt.update(raw, time.monotonic())
            else:
                # Aynı odak uzaklığı hem Z (derinlik) hem X/Y dönüşümünde kullanılır
                tracker.tracker.focal_length_px = focal_px
                pose, stamp, seq = tracker.latest_measurement()
                now = time.monotonic()
                # Filtre yalnızca yeni kamera ölçümüyle (~30 Hz) ve ölçüm zamanıyla güncellenir;
                # aynı pozu her render karesinde tekrar beslemek titremeye yol açar.
                if pose is not None and seq != last_seq:
                    last_seq = seq
                    meas = normalizer.normalize(pose)
                    if gate.accept(meas, stamp):   # tek karelik sıçramalar elenir
                        if lost:
                            # Yüz geri geldi: eski hız/zaman durumu atılır, görüntü zıplamasın
                            # diye merkeze dönmüş konumdan yeni konuma yumuşak geçilir.
                            lost = False
                            blend_from = filt.state or (0.0, 0.0, NEUTRAL_Z_CM)
                            blend_t0 = now
                            filt.reset()
                        filt.update(meas, stamp)
                        last_ok_t = stamp
                        lat_ms += 0.1 * ((now - stamp) * 1000.0 - lat_ms)
                        meas_count += 1
                if now - meas_t0 >= 1.0:
                    meas_hz, meas_count, meas_t0 = meas_count / (now - meas_t0), 0, now
                if now - last_ok_t >= FACE_LOST_TIMEOUT_S:
                    status = "yuz yok"
                    if not lost:
                        lost = True
                        gate.reset()
                    if filt.state is not None:
                        filt.set_state(decay_toward(filt.state, (0.0, 0.0, NEUTRAL_Z_CM),
                                                    dt, RETURN_TAU_S))

            if filt.state is not None:
                if use_mouse or status != "takip":
                    shown = filt.state
                else:
                    now = time.monotonic()
                    target = filt.predict(now, PREDICT_HORIZON_S, PREDICT_AXES, fade=PREDICT_FADE_S,
                                          lead=settings.predict_lead_ms / 1000.0 + SHOW_TAU_S)
                    if blend_from is not None:
                        k = (now - blend_t0) / REACQUIRE_BLEND_S
                        if k >= 1.0:
                            blend_from = None
                        else:
                            target = blend(blend_from, target, k)
                    shown = decay_toward(shown or target, target, dt, SHOW_TAU_S)
                head = head_to_eye_cm(*shown, FRAME_W, FRAME_H, focal_px, cam_offset)
                eye = amplify_eye(head, eye_gain, cam_offset)

            fresh = use_mouse or time.monotonic() - last_ok_t <= GAME_STALE_S
            sounds.wind(game is not None or dodge is not None)
            if dodge:
                for kind, side in dodge.update(dt, head, fresh, eye_gain, cam_offset, renderer.game_stage()):
                    if kind == HIT:
                        sounds.play(sound.HIT)
                        continue
                    sounds.play(sound.WHOOSH, side)
                    if kind == NEAR_MISS:
                        sounds.play(sound.NEAR, side)
                score_text.show(status_text(dodge, settings.dodge_best), time.monotonic(), duration=0.5)

            renderer.draw(eye, dt, present=False,
                          stereo_ipd_cm=settings.ipd_cm if settings.stereo >= 0.5 else None,
                          light=game.light if game else 1.0, firefly=game.marker(eye[0]) if game else None,
                          balls=dodge.sprites(eye_gain, cam_offset) if dodge else None,
                          flash=dodge.flash if dodge else 0.0)
            if dodge and dodge.done and dodge.flash <= 0.0:   # son vuruşun kızarması görünsün
                end_dodge()
            if game:
                story = game.update(dt, renderer.firefly_visible, fresh)
                if story:
                    notice.show(story, time.monotonic(), duration=STORY_S)
                    sounds.play(sound.CATCH)
            if recorder.active:
                # Kare, ekrana basılmadan ve panel çizilmeden ÖNCE okunur (flip sonrası arka tampon
                # tanımsız; panel videoya girmesin)
                if recorder.due():
                    cam_frame, cam_pose = tracker.latest_frame() if tracker else (None, None)
                    if cam_pose is not None and time.monotonic() - tracker.latest_measurement()[1] > 0.5:
                        cam_pose = None   # yüz kaybolmuş: eski göz işaretlerini gösterme
                    recorder.capture(renderer.grab_frame(), cam_frame, cam_pose, eye[2])
            if shot_requested:
                shot_requested = False
                try:
                    path = save_screenshot(renderer.grab_frame())
                    print("[GÖRÜNTÜ] Kaydedildi:", path)
                    notice.show(f"Ekran görüntüsü: goruntuler/{os.path.basename(path)}", time.monotonic())
                except OSError as exc:
                    print("[HATA] Ekran görüntüsü kaydedilemedi:", exc)
                    notice.show("Ekran görüntüsü kaydedilemedi", time.monotonic(), error=True)
            panel.draw(renderer.size, pygame.mouse.get_pos())
            notice.draw(renderer.size, time.monotonic())
            if dodge:
                score_text.draw(renderer.size, time.monotonic())
            pygame.display.flip()

            if hud and time.monotonic() - caption_t >= HUD_INTERVAL_S:
                # Başlığı değiştirmek pencere sistemine gidip gelen bir çağrı; saniyede birkaç kez yeterli
                caption_t = time.monotonic()
                rec = f" | REC {recorder.elapsed():.0f}s" if recorder.active else (
                    f" | kaydedildi: {os.path.basename(last_saved)}" if last_saved else "")
                trk = "" if use_mouse else f"gec={lat_ms:.0f}ms olc={meas_hz:.0f}Hz | "
                pygame.display.set_caption(
                    f"Parallaks | {clock.get_fps():.0f} FPS | {status} | {trk}"
                    f"Z={eye[2]:.0f}cm | f={focal_mult:.2f} off={cam_offset:.1f} yum={smooth:.2f}{rec}")
    finally:
        end_dodge()     # çıkarken süren turun rekoru da kaydedilsin
        shutdown(recorder, renderer, settings, gain, tracker)


def shutdown(recorder, renderer, settings, gain, tracker):
    """Çıkış adımları sırayla; kayıt/ayar adımlarından biri hata verse de kamera ve pygame kapanır."""
    try:
        if recorder.active:
            print("[KAYIT] Kaydedildi:", recorder.stop())
        renderer.save_view()
        settings.parallax_gain = gain
        settings.save()
    finally:
        if tracker:
            tracker.stop()
        pygame.quit()


if __name__ == "__main__":
    main()
