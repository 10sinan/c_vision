# c_vision — Ekran bir pencere olsun

<img src="docs/orman.gif" width="100%" alt="Baş hareketiyle ağaçların arkasını gösteren orman sahnesi">

**Webcam başını izler, ekran bir pencereye dönüşür.**

<img src="docs/karsilastir.gif" width="100%" alt="Solda baş oynasa da değişmeyen düz ekran, sağda başla birlikte değişen c_vision">

## Nasıl çalışır

<img src="docs/boru_hatti.gif" width="100%" alt="Kamera, yüz noktaları, göz konumu, süzgeç, pencere hesabı, ekran">

**Yüz noktaları:** 478 noktadan dört göz köşesi seçilir, aralarındaki uzaklık derinliği verir.

<img src="docs/yuz_ag.gif" width="100%" alt="Başla birlikte dönen yüz noktası ağı, turuncu göz köşeleri ve hesaplanan konum">

**Süzgeç:** ölçüm yumuşatılır ve biraz ileri tahmin edilir. Titreme eski süzgece göre yaklaşık 4 kat az.

<img src="docs/titreme.gif" width="100%" alt="Eski One Euro süzgeci ile alfa-beta süzgecinin titreme karşılaştırması">

**Off-axis frustum:** göz kayınca görüş piramidi de kayar, ekran sabit bir pencere gibi kalır.

<img src="docs/frustum.gif" width="100%" alt="Üstten görünüm: göz hareket ettikçe kayan görüş piramidi ve ekranda görünen kare">

## Sahneler

| Forest | Japon bahçesi | Kulübe |
|:---:|:---:|:---:|
| ![Forest](docs/forest.gif) | ![Japon bahçesi](docs/japon.gif) | ![Kulübe](docs/kulube.gif) |

## Kurulum

```bash
python -m venv venv && source venv/bin/activate && pip install -r requirements.txt
python main.py            # kamerayla
python main.py --mouse    # kamerasız: fare = baş
```

Bir `.glb` / `.gltf` / `.obj` dosyasını `models/` klasörüne koy ya da pencereye sürükleyip bırak.
Model dosyaları repoda yok.

<details>
<summary><b>Tuşlar</b></summary>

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

</details>

<details>
<summary><b>"Orman" sahnesini kurma</b></summary>

Bu sahnede oda yoktur: ormanın içinde durursun, ekranı tamamen kaplar ve başını oynatınca ağaçların arkası görünür.
[Dirt Road Through Forest](https://sketchfab.com/3d-models/update-dirt-road-through-forest-c4676cdf7715484382400ff63faffd45)
modelini GLB olarak indir (ücretsiz Sketchfab üyeliği ister) ve adını değiştirmeden
(`update_dirt_road_through_forest.glb`) `models/` klasörüne koy.

</details>

<details>
<summary><b>Dosyalar</b></summary>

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

</details>

<details>
<summary><b>Model atıfları</b></summary>

| Sahne | Model | Yapan | Lisans |
|---|---|---|---|
| Orman | [[UPDATE] Dirt Road Through Forest](https://sketchfab.com/3d-models/update-dirt-road-through-forest-c4676cdf7715484382400ff63faffd45) | [99.Miles](https://sketchfab.com/99.Miles) | [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/) |
| Forest | [Diorama - Forest Loner](https://sketchfab.com/3d-models/diorama-forest-loner-d1b44188cc9a4a8d82f1220d4b8de0d6) | [RobbeDumoulin](https://sketchfab.com/RobbeDumoulin) | [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/) |
| Japon bahçesi | [Low poly Japanese retro pavilion pond scene](https://sketchfab.com/3d-models/low-poly-japanese-retro-pavilion-pond-scene-f46ce5db1c994a54aad9fd23d3080827) | [3D Model Messenger](https://sketchfab.com/buzhuiqingyun) | [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/) |
| Kulübe | [Cabin On The Edge](https://sketchfab.com/3d-models/cabin-on-the-edge-f37c87c9bf2d417d927f8859e057eacb) | [Keppu](https://sketchfab.com/Keppu) | [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/) |

</details>
