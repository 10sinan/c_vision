# CLAUDE.md

## Proje
Webcam ile baş takibi yapan gerçek zamanlı 3B paralaks ("ekran bir pencere" yanılsaması). MediaPipe yüz
noktalarından göz konumu (cm) çıkarılır, off-axis `glFrustum` ile ekranın arkasındaki oda/model gerçek
derinlikte görünür. Python 3, OpenCV, MediaPipe (<1.0), pygame-ce, PyOpenGL (sabit boru hattı + GLSL 1.20
gölge), numpy, trimesh. Kod yorumları ve arayüz metinleri Türkçe.

## Komutlar
- Kurulum: `python -m venv venv && source venv/bin/activate && pip install -r requirements.txt`
- Çalıştır: `python main.py` (kamera) · `python main.py --mouse` (kamerasız, fare = baş)
  · `python main.py --mouse --model forest.glb` (menüyü atlar). Tuşlar `main.py` docstring'inde.
- Test: `python -m unittest discover -p "test_*.py"` · tek test: `python -m unittest test_off_axis`
- Lint, build, CI yok. Testler yalnızca OpenGL'siz saf modülleri kapsar; GL/çizim kodu elle denenir.
- Ekrana bakmadan çizim kontrolü: `pygame.display.flip`'i no-op yap, `draw(..., present=False)`,
  sonra `renderer.grab_frame()` (GL_BACK okur; bu Wayland kurulumunda GL_FRONT siyah döner).

## Yapı (veri akışı)
1. `head_tracker.py` — kamera + MediaPipe → `{x_px, y_px, z_cm}`. Göz merkezi göz köşelerinden
   (33/133, 362/263), iris değil (bakışla oynar). Z, göz arası mesafeden (pinhole) gelir.
2. `tracker_thread.py` — kamera arka planda; döngü `latest_measurement()` → `(pose, stamp, seq)`.
3. `signal_filter.py` — normalizasyon, `OneEuroFilter` (+ X/Y tahmini), aykırı değer kapısı.
4. `off_axis.py` — saf matematik: göz cm konumu, asimetrik frustum, `amplify_eye`.
5. `model_loader.py` — .glb/.gltf (trimesh) ve .obj → parça listesi; .glb `.cache/` önbelleği.
6. `renderer.py` — çizim; `shadows.py` gölge haritası; `effects.py` prosedürel efektler.
7. `main.py` — hepsini bağlar; `menu.py`, `panel.py`, `settings.py`, `calibration.py`,
   `recorder.py`, `thumbnails.py`, `room_grid.py` yardımcılar. `stageN_demo.py`: eski adımlar, bağımsız.
Koordinatlar: ekran z=0 merkezde, oda z<0, izleyici z>0, X sağ, Y yukarı, birim cm.

## Kurallar ve kalıplar
- Saf hesaplar OpenGL'siz modüllerde/fonksiyonlarda tutulur ve `test_<modül>.py` ile test edilir;
  GL'e dokunan kısım ince bırakılır (ör. `panel.draw`, `Renderer`).
- Panel satırları kendi kodunu çalıştırmaz, mevcut klavye tuşunu `KEYDOWN` olarak gönderir:
  yeni ayar = önce tuş, sonra `Row`.
- Efekt konumları yalnızca `t`'nin saf fonksiyonu (durum biriktirilmez → sınırlar garanti, FPS'ten bağımsız).
- Efekt geometrisi `renderer._draw_arrays` ile toplu çizilir; parçacık başına `glBegin/glVertex` döngüsü
  kare başına milisaniyeler harcar.
- Kullanıcı ayarı `settings.json`, model başına görünüm `<model>.view.json` (ikisi de gitignore'da).
- Önbellekler anahtarı dosyanın mtime+boyutu olan dosya adlarıyla tutulur, eskileri silinir
  (`.thumbs/`, `.cache/`). Yükleyici çıktısı değişirse `model_loader.CACHE_VERSION` artırılmalı.

## Dikkat
- Aynı `focal_px` (= `FRAME_W * focal_mult`) hem Z tahmininde hem X/Y dönüşümünde kullanılmalı.
- Filtre yalnızca yeni kamera ölçümünde (~30 Hz, ölçüm zamanıyla) güncellenir, her karede değil.
- trimesh'te `scene.dump()` kullanma (dokuları kopyalar, 85 parçalı sahnede >3.5 GB bellek).
- `GL_POINT_SMOOTH` kullanma: bu makinedeki radeonsi sürücüsünde hiç çizmiyor.
- Gölge shader'ı `gl_ClipVertex` yazmak zorunda, yoksa cam kesim düzlemi her şeyi keser.
- Kayıt karesi `flip`'ten önce okunur (sonrasında arka tampon tanımsız); panel ondan sonra çizilir.
- `face_landmarker.task` repoda; silinirse `head_tracker` internetten indirir.
- `kayitlar/` yüz içeren videolar: commit etme, paylaşma. Model dosyaları (`*.glb`) gitignore'da.
- Kamera donanımda 30 fps ile sınırlı; gecikmeyi yazılım bunun altına indiremez.

## Çalışma kuralları
- Türkçe, kısa ve eleştirel ol.
- Belirsizse sor; büyük işlerde önce plan sun.
- En basit çözümü uygula, istenmeyen değişiklik yapma.
- Değişiklikten sonra test et; çalıştırmadığına "çalışıyor" deme.
- Silme, migration, deploy, commit ve push öncesi onay al.
- Gizli anahtarları koda yazma.
