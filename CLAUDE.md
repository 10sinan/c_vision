# CLAUDE.md

## Proje
Webcam ile baş takibi yapan gerçek zamanlı 3B paralaks ("ekran bir pencere" yanılsaması). MediaPipe yüz
noktalarından göz konumu (cm) çıkarılır, off-axis `glFrustum` ile ekranın arkasındaki oda/model gerçek
derinlikte görünür. PyOpenGL sabit boru hattı + GLSL 1.20 gölge. Kod yorumları ve arayüz metinleri Türkçe.

## Komutlar
- Çalıştır: `python main.py` (kamera) · `python main.py --mouse` (kamerasız, fare = baş)
  · `python main.py --mouse --model forest.glb` (menüyü atlar). Tuşlar `main.py` docstring'inde.
- Test: `python -m unittest` · tek test: `python -m unittest tests.test_off_axis`
- Lint, build, CI yok. Testler yalnızca OpenGL'siz saf modülleri kapsar; GL/çizim kodu elle denenir.
- Ekrana bakmadan çizim kontrolü: `pygame.display.flip`'i no-op yap, `draw(..., present=False)`,
  sonra `renderer.grab_frame()` (GL_BACK okur; bu Wayland kurulumunda GL_FRONT siyah döner).

## Yapı
`main.py` + `cvision/` paketi (`tracking`, `scene`, `ui`, `output`), `tests/`, `demos/`, `models/`, `assets/`.
Dosyaların görevleri README'deki "Dosyalar" tablosunda. Proje kökü yolları `cvision/paths.py`'den alınır (`__file__` kullanma).
Koordinatlar: ekran z=0 merkezde, oda z<0, izleyici z>0, X sağ, Y yukarı, birim cm.

## Kurallar ve kalıplar
- Saf hesaplar OpenGL'siz modüllerde/fonksiyonlarda tutulur ve `tests/test_<modül>.py` ile test edilir;
  GL'e dokunan kısım ince bırakılır (ör. `panel.draw`, `Renderer`).
- Panel satırları kendi kodunu çalıştırmaz, mevcut klavye tuşunu `KEYDOWN` olarak gönderir:
  yeni ayar = önce tuş, sonra `Row`.
- Efekt konumları yalnızca `t`'nin saf fonksiyonu (durum biriktirilmez → sınırlar garanti, FPS'ten bağımsız).
- Efekt geometrisi `renderer._draw_arrays` ile toplu çizilir; parçacık başına `glBegin/glVertex` döngüsü
  kare başına milisaniyeler harcar.
- Kullanıcı ayarı `settings.json`, model başına görünüm `<model>.view.json` (ikisi de gitignore'da).
- Önbellekler anahtarı dosyanın mtime+boyutu olan dosya adlarıyla tutulur, eskileri silinir
  (`.thumbs/`, `.cache/`). Yükleyici çıktısı değişirse `model_loader.CACHE_VERSION` artırılmalı.

- Mekân sahneleri (`scene/environment.py`, dosya adına bağlı): oda/sığdırma yok sayılır, izleyici sahnenin içindedir;
  kullanıcı ayarları yerleşimin üstüne eklenir. Yeni mekân = `ENVIRONMENTS`'a yeni satır.

## Dikkat
- Göz merkezi göz köşelerinden (33/133, 362/263) alınır, iristen değil: iris bakışla oynar.
- Aynı `focal_px` (= `FRAME_W * focal_mult`) hem Z tahmininde hem X/Y dönüşümünde kullanılmalı.
- Filtre yalnızca yeni kamera ölçümünde (~30 Hz, ölçüm zamanıyla) güncellenir, her karede değil.
- trimesh'te `scene.dump()` kullanma (dokuları kopyalar, 85 parçalı sahnede >3.5 GB bellek).
- `GL_POINT_SMOOTH` kullanma: bu makinedeki radeonsi sürücüsünde hiç çizmiyor.
- Gölge shader'ı `gl_ClipVertex` yazmak zorunda, yoksa cam kesim düzlemi her şeyi keser.
- Kayıt karesi `flip`'ten önce okunur (sonrasında arka tampon tanımsız); panel ondan sonra çizilir.
- `assets/face_landmarker.task` repoda; silinirse `head_tracker` internetten indirir.
- `kayitlar/` yüz içeren videolar: commit etme, paylaşma. Model dosyaları (`*.glb`) gitignore'da.
- Kamera donanımda 30 fps ile sınırlı; gecikmeyi yazılım bunun altına indiremez.

## Çalışma kuralları
- Türkçe, kısa ve eleştirel ol.
- Belirsizse sor; büyük işlerde önce plan sun.
- En basit çözümü uygula, istenmeyen değişiklik yapma.
- Değişiklikten sonra test et; çalıştırmadığına "çalışıyor" deme.
- Silme, migration, deploy, commit ve push öncesi onay al.
- Gizli anahtarları koda yazma.
