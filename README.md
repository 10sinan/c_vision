# c_vision — Ekran bir pencere olsun

Webcam başını izler, ekran bir pencereye dönüşür: başını oynattıkça arkadaki sahne gerçek derinlikte görünür.

![Baş hareketiyle kayan sahne](docs/demo.gif)

## Nasıl çalışır

```mermaid
flowchart LR
    A[📷 Kamera] --> B[🙂 Yüz noktaları<br/>MediaPipe]
    B --> C[👁️ Göz konumu<br/>cm cinsinden]
    C --> D[〰️ Titreme süzgeci]
    D --> E[🪟 Pencere hesabı<br/>off-axis frustum]
    E --> F[🖥️ Ekran<br/>OpenGL]
```

## Görüntüler

| Orman | Japon bahçesi | Araba |
|:---:|:---:|:---:|
| ![Orman](docs/forest.png) | ![Japon bahçesi](docs/japon_bahcesi.png) | ![Araba](docs/araba.png) |

## Kurulum

```bash
python -m venv venv && source venv/bin/activate && pip install -r requirements.txt
python main.py            # kamerayla
python main.py --mouse    # kamerasız: fare = baş
```

> Model dosyaları (`.glb`) repoda yok. Bir `.glb` / `.gltf` / `.obj` dosyasını `models/` klasörüne koy
> ya da pencereye sürükleyip bırak.

## Tuşlar

| Tuş | Ne yapar |
|---|---|
| `Tab` | Ayar paneli |
| `Y` | "Kayıp Ateşböcekleri" oyunu (orman sahnesinde) |
| `M` | Sahne menüsü |
| `W` `A` `S` `D` | Yaklaştır / döndür |
| `J` | Gölgeler |
| `E` / `N` | Efektler / efekt türü |
| `K` | Mesafe kalibrasyonu |
| `F12` | Ekran görüntüsü |
| `V` | Video kaydı |
| `F` / `Q` | Tam ekran / çıkış |

Tam liste: [`main.py`](main.py) başındaki açıklama.

## Dosyalar

| Yer | Ne işe yarar |
|---|---|
| `main.py` | Hepsini birleştiren ana program |
| **`cvision/tracking/`** | **Kamera ve baş takibi** |
| `head_tracker.py` | Kameradan yüzü bulur, göz konumunu çıkarır |
| `tracker_thread.py` | Kamerayı arka planda okur |
| `signal_filter.py` | Titremeyi yumuşatır, hatalı ölçümleri atar |
| **`cvision/scene/`** | **Sahne ve çizim** |
| `off_axis.py` | "Pencere" matematiği |
| `renderer.py` · `shadows.py` | Sahneyi çizer · gölgeler |
| `effects.py` | Yaprak, yağmur, kar, ateşböceği |
| `model_loader.py` · `view_config.py` | 3B modelleri yükler · model başına görünüm |
| `room_grid.py` | Oda çizgileri |
| **`cvision/ui/`** | **Ekranlar** |
| `menu.py` · `thumbnails.py` | Sahne menüsü · menü küçük resimleri |
| `panel.py` · `calibration.py` | Ayar paneli · mesafe kalibrasyonu |
| **`cvision/output/`** | **Kayıt:** `recorder.py` (video), `screenshot.py` (ekran görüntüsü) |
| `cvision/game.py` | Ateşböceği oyununun kuralları ve hikâyesi |
| `cvision/settings.py` · `paths.py` | Genel ayarlar · proje klasörleri |
| `models/` | 3B modellerin konduğu klasör (içindekiler repoda yok) |
| `assets/` | Yüz tanıma dosyası |
| `demos/` | İlk denemeler: `python -m demos.stage1_demo` |
| `tests/` | Testler: `python -m unittest` |
