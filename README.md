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

![Orman: ekranı kaplayan sahne](docs/orman.png)

| Forest | Japon bahçesi | Araba |
|:---:|:---:|:---:|
| ![Forest](docs/forest.png) | ![Japon bahçesi](docs/japon_bahcesi.png) | ![Araba](docs/araba.png) |

## Kurulum

```bash
python -m venv venv && source venv/bin/activate && pip install -r requirements.txt
python main.py            # kamerayla
python main.py --mouse    # kamerasız: fare = baş
```

> Model dosyaları (`.glb`) repoda yok. Bir `.glb` / `.gltf` / `.obj` dosyasını `models/` klasörüne koy
> ya da pencereye sürükleyip bırak.

### "Orman" sahnesi

Bu sahnede oda yoktur: ormanın içinde durursun, ekranı tamamen kaplar ve başını oynatınca ağaçların arkası görünür.
[Dirt Road Through Forest](https://sketchfab.com/3d-models/update-dirt-road-through-forest-c4676cdf7715484382400ff63faffd45)
modelini GLB olarak indir (ücretsiz Sketchfab üyeliği ister) ve adını değiştirmeden
(`update_dirt_road_through_forest.glb`) `models/` klasörüne koy.

> "[UPDATE] Dirt Road Through Forest", yapan: [99.Miles](https://sketchfab.com/99.Miles),
> lisans: [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/).

## Tuşlar

| Tuş | Ne yapar |
|---|---|
| `Tab` | Ayar paneli |
| `Y` | "Kayıp Ateşböcekleri" oyunu ("Forest" sahnesinde) |
| `X` / `Z` | Kaçma oyunu: rekor turu / 30 saniyelik gösteri turu (her sahnede) |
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
| `environment.py` | Ekranı kaplayan mekân sahnelerinin (Orman) yerleşimi |
| `room_grid.py` | Oda çizgileri |
| **`cvision/ui/`** | **Ekranlar** |
| `menu.py` · `thumbnails.py` | Sahne menüsü · menü küçük resimleri |
| `panel.py` · `calibration.py` | Ayar paneli · mesafe kalibrasyonu |
| **`cvision/output/`** | **Kayıt:** `recorder.py` (video), `screenshot.py` (ekran görüntüsü) · `sound.py` (oyun sesleri) |
| `cvision/game.py` | Ateşböceği oyununun kuralları ve hikâyesi |
| `cvision/dodge.py` | Kaçma oyununun kuralları |
| `cvision/settings.py` · `paths.py` | Genel ayarlar · proje klasörleri |
| `models/` | 3B modellerin konduğu klasör (içindekiler repoda yok) |
| `assets/` | Yüz tanıma dosyası |
| `demos/` | İlk denemeler: `python -m demos.stage1_demo` |
| `tests/` | Testler: `python -m unittest` |
