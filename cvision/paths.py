"""Proje klasörleri. Kod dosyaları taşınsa da ayarlar, önbellekler ve kayıtlar hep proje kökünde kalır."""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")
ASSETS_DIR = os.path.join(ROOT, "assets")
