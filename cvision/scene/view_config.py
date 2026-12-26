"""
Model başına görünüm ayarları (<model>.view.json) için doğrulama (OpenGL'siz, test edilebilir).

Dosya elle düzenlenebilir ya da bozulabilir: yalnızca doğru türde ve geçerli değerler kabul edilir,
gerisi yok sayılır (o alan varsayılanda kalır).
"""

import json
import math

VIEW_DEFAULTS = {"model_scale": 1.0, "cover": True, "depth": 0.0, "yaw": 0.0, "pitch": 0.0,
                 "effects": True, "fx_density": 1.0, "fx_kind": 0, "look": 0, "shadows": True,
                 "popout": True, "room": True}


def _is_number(v):
    # bool, int'in alt sınıfıdır: true/false sayı yerine geçmesin
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def parse_view(saved, n_kinds, n_looks):
    """
    :param saved: json'dan okunan değer (sözlük olmayabilir)
    :param n_kinds: efekt türü sayısı (fx_kind 0..n_kinds-1)
    :param n_looks: ışık/sis ön ayarı sayısı (look 0..n_looks-1)
    :return: yalnızca geçerli alanları içeren sözlük
    """
    if not isinstance(saved, dict):
        return {}
    limits = {"fx_kind": n_kinds, "look": n_looks}
    out = {}
    for k, default in VIEW_DEFAULTS.items():
        if k not in saved:
            continue
        v = saved[k]
        if isinstance(default, bool):
            if isinstance(v, bool):          # "false" yazısı True olmasın
                out[k] = v
        elif not _is_number(v):
            continue
        elif k in limits:
            out[k] = min(max(int(v), 0), limits[k] - 1)
        else:
            out[k] = float(v)
    return out


def load_view(path, n_kinds, n_looks):
    """Dosyayı okur; yoksa/bozuksa boş sözlük döner."""
    try:
        with open(path) as fh:
            saved = json.load(fh)
    except (OSError, ValueError, TypeError):
        return {}
    return parse_view(saved, n_kinds, n_looks)


def save_view(path, values):
    """Görünüm ayarlarını yazar; yazılamazsa uyarı yazdırır, çökmez. :return: yazıldıysa True"""
    try:
        with open(path, "w") as fh:
            json.dump(values, fh, indent=2)
    except OSError as exc:
        print("[UYARI] Görünüm ayarları kaydedilemedi:", exc)
        return False
    return True
