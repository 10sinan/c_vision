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

> Model dosyaları (`.glb`) repoda yok. Bir `.glb` / `.gltf` / `.obj` dosyasını proje klasörüne koy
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

| Dosya | Ne işe yarar |
|---|---|
| `main.py` | Hepsini birleştiren ana program |
| `head_tracker.py` | Kameradan yüzü bulur, göz konumunu çıkarır |
| `tracker_thread.py` | Kamerayı arka planda okur |
| `signal_filter.py` | Titremeyi yumuşatır, hatalı ölçümleri atar |
| `off_axis.py` | "Pencere" matematiği |
| `renderer.py` | Sahneyi çizer |
| `game.py` | Ateşböceği oyununun kuralları ve hikâyesi |
| `shadows.py` | Gölgeler |
| `effects.py` | Yaprak, yağmur, kar, ateşböceği |
| `model_loader.py` | 3B modelleri yükler |
| `menu.py` · `panel.py` | Sahne menüsü · ayar paneli |
| `calibration.py` · `settings.py` · `view_config.py` | Kalibrasyon · genel ayarlar · model başına görünüm |
| `recorder.py` · `screenshot.py` | Video kaydı · ekran görüntüsü |
| `room_grid.py` · `thumbnails.py` | Oda çizgileri · menü küçük resimleri |
| `stageN_demo.py` | İlk denemeler (tek başına çalışır) |
| `test_*.py` | Testler: `python -m unittest discover -p "test_*.py"` |
