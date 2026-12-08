"""
3B model yükleyici (OpenGL'den bağımsız).
  - .obj         : basit kendi ayrıştırıcımız (yalnızca geometri, gri)
  - .glb / .gltf : trimesh ile; her parça kendi dokusu (texture) ve UV'leriyle gelir

Çıktı: parça listesi. Her parça bir sözlük:
  vertices (V,3) float32, normals (V,3) float32, faces (F,3) uint32,
  uv (V,2) float32 | None, image PIL.Image | None, color (4,) float32 0..1,
  vcolors (V,4) float32 0..1 | None

Önbellek (.glb): trimesh ayrıştırması büyük sahnelerde saniyeler sürüyor (çoğu malzeme dokusu dönüşümü).
İlk açılışta parçalar `.cache/<ad>-<mtime>-<boyut>-v<sürüm>.npz` dosyasına (sıkıştırılmış) yazılır, sonraki açılışlarda
oradan okunur. Model dosyası değişince anahtar değişir, eski önbellek silinir. Önbellek okunamaz ya da
yazılamazsa model normal yoldan yüklenir. Dokular RGBA olarak saklanır (renderer zaten RGBA'ya çevirir).
.gltf önbelleğe alınmaz: dış dosyalara (bin/png) bağlıdır, onların değişikliği anahtarda görünmez.
"""

import os
import re
import tempfile
import zipfile

import numpy as np

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
CACHE_VERSION = 1      # parça biçimi ya da yükleyici çıktısı değişirse artırın (eski önbellekler geçersiz olur)
MODEL_EXTENSIONS = (".glb", ".gltf", ".obj")


def is_supported_model(path):
    """Dosya uzantısı yüklenebilir bir model mi? (büyük/küçük harf fark etmez)"""
    return os.path.splitext(path)[1].lower() in MODEL_EXTENSIONS


def unsupported_message(path):
    """Desteklenmeyen dosya bırakıldığında ekranda gösterilen uyarı."""
    return f"Desteklenmeyen dosya: {os.path.basename(path)}  (yalnızca {', '.join(MODEL_EXTENSIONS)})"


def load_model(path, cache_dir=CACHE_DIR):
    """:param cache_dir: .glb önbellek klasörü; None = önbellek kullanma"""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".obj":
        return [_part_from_triangles(load_obj(path))]
    if ext == ".glb" and cache_dir is not None:
        return _load_glb_cached(path, cache_dir)
    if ext in (".glb", ".gltf"):
        return load_gltf(path)
    raise ValueError(f"Desteklenmeyen format '{ext}'. .obj, .glb veya .gltf kullanın.")


def model_bounds(parts):
    """:return: (lo, hi) tüm parçaları kapsayan kutu."""
    allv = np.concatenate([p["vertices"] for p in parts])
    return allv.min(axis=0), allv.max(axis=0)


# --------------------------------------------------------------------------- önbellek

def cache_path(model_path, cache_dir=CACHE_DIR):
    """:return: önbellek dosyası yolu; anahtar model dosyasının mtime'ı ve boyutu (değişince yenilenir)."""
    st = os.stat(model_path)
    stem = os.path.splitext(os.path.basename(model_path))[0]
    return os.path.join(cache_dir, f"{stem}-{st.st_mtime_ns}-{st.st_size}-v{CACHE_VERSION}.npz")


def _load_glb_cached(path, cache_dir):
    cached = cache_path(path, cache_dir)
    try:
        return load_parts(cached)
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):   # yok / bozuk -> normal yükle, yeniden yaz
        pass
    parts = load_gltf(path)
    try:
        save_parts(parts, cached)
        _prune_stale(path, cached, cache_dir)
    except OSError as e:
        print(f"[UYARI] Model önbelleği yazılamadı ({cached}): {e}")
    return parts


def _prune_stale(model_path, keep, cache_dir):
    """Aynı modelin eski (mtime/boyutu/sürümü farklı) önbelleklerini siler."""
    stem = os.path.splitext(os.path.basename(model_path))[0]
    pattern = re.compile(re.escape(stem) + r"-\d+-\d+-v\d+\.npz")
    for name in os.listdir(cache_dir):
        path = os.path.join(cache_dir, name)
        if path != keep and pattern.fullmatch(name):
            os.remove(path)


def save_parts(parts, path):
    """Parça listesini tek bir .npz dosyasına yazar (önce geçici dosyaya, sonra yerine taşınır)."""
    images, image_index, seen = [], [], {}
    for p in parts:
        img = p["image"]
        if img is None:
            image_index.append(-1)
            continue
        if id(img) not in seen:                    # parçalar aynı dokuyu paylaşabilir: bir kez saklanır
            seen[id(img)] = len(images)
            images.append(img)
        image_index.append(seen[id(img)])
    with_uv = [p for p in parts if p["uv"] is not None]
    with_vc = [p for p in parts if p["vcolors"] is not None]
    arrays = {
        "n_verts": np.array([len(p["vertices"]) for p in parts], np.int64),
        "n_faces": np.array([len(p["faces"]) for p in parts], np.int64),
        "vertices": np.concatenate([p["vertices"] for p in parts]).astype(np.float32),
        "normals": np.concatenate([p["normals"] for p in parts]).astype(np.float32),
        "faces": np.concatenate([p["faces"] for p in parts]).astype(np.uint32),
        "colors": np.array([p["color"] for p in parts], np.float32).reshape(-1, 4),
        "has_uv": np.array([p["uv"] is not None for p in parts]),
        "uv": (np.concatenate([p["uv"] for p in with_uv]) if with_uv else np.zeros((0, 2))).astype(np.float32),
        "has_vcolors": np.array([p["vcolors"] is not None for p in parts]),
        "vcolors": (np.concatenate([p["vcolors"] for p in with_vc]) if with_vc
                    else np.zeros((0, 4))).astype(np.float32),
        "image_index": np.array(image_index, np.int64),
    }
    for k, img in enumerate(images):
        arrays[f"image{k}"] = np.asarray(img.convert("RGBA"))
    folder = os.path.dirname(path) or "."
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez_compressed(fh, **arrays)   # dokular yer kaplıyor: ~yarı boyut, okuma +0.1 s
        os.replace(tmp, path)
    except BaseException:
        os.remove(tmp)
        raise


def load_parts(path):
    """save_parts ile yazılmış dosyayı parça listesine çevirir (aynı doku = aynı PIL nesnesi)."""
    from PIL import Image
    with np.load(path) as z:
        a = {k: z[k] for k in z.files}
    images = {}
    parts = []
    vo = fo = uo = co = 0
    for i, (nv, nf) in enumerate(zip(a["n_verts"], a["n_faces"])):
        part = {
            "vertices": a["vertices"][vo:vo + nv],
            "normals": a["normals"][vo:vo + nv],
            "faces": a["faces"][fo:fo + nf],
            "color": a["colors"][i].copy(),
            "uv": None, "vcolors": None, "image": None,
        }
        if a["has_uv"][i]:
            part["uv"] = a["uv"][uo:uo + nv]
            uo += nv
        if a["has_vcolors"][i]:
            part["vcolors"] = a["vcolors"][co:co + nv]
            co += nv
        k = int(a["image_index"][i])
        if k >= 0:
            if k not in images:
                images[k] = Image.fromarray(a[f"image{k}"])   # (h, w, 4) uint8 -> RGBA
            part["image"] = images[k]
        vo += nv
        fo += nf
        parts.append(part)
    if not parts or vo != len(a["vertices"]) or fo != len(a["faces"]):
        raise ValueError(f"{path}: önbellek tutarsız")
    return parts


# --------------------------------------------------------------------------- glTF

def load_gltf(path):
    import trimesh
    scene = trimesh.load(path)
    if isinstance(scene, trimesh.Trimesh):
        instances = [(scene, np.eye(4))]
    else:
        # Sahne grafiğini kendimiz dolaşıyoruz: scene.dump() her parça için dokuları
        # kopyalıyor ve büyük sahnelerde GB'larca bellek harcıyor.
        instances = []
        for node in scene.graph.nodes_geometry:
            transform, geom_name = scene.graph[node]
            instances.append((scene.geometry[geom_name], transform))
    parts = [p for p in (_part_from_mesh(m, T) for m, T in instances) if p is not None]
    if not parts:
        raise ValueError(f"{path}: çizilebilir geometri bulunamadı.")
    return parts


def _part_from_mesh(m, transform):
    import trimesh
    if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
        return None
    T = np.asarray(transform, dtype=np.float64)
    verts = m.vertices @ T[:3, :3].T + T[:3, 3]
    normals = m.vertex_normals @ np.linalg.inv(T[:3, :3])   # normal dönüşümü: (M^-1)^T
    faces = np.asarray(m.faces)
    if np.linalg.det(T[:3, :3]) < 0:                        # aynalama: üçgen yönünü düzelt
        faces = faces[:, ::-1]
    part = {
        "vertices": np.ascontiguousarray(verts, dtype=np.float32),
        "normals": np.ascontiguousarray(normals, dtype=np.float32),
        "faces": np.ascontiguousarray(faces, dtype=np.uint32),
        "uv": None, "image": None, "vcolors": None,
        "color": np.array([0.8, 0.8, 0.85, 1.0], dtype=np.float32),
    }
    vis = m.visual
    if vis.kind == "texture":
        mat = vis.material
        factor = getattr(mat, "baseColorFactor", None)
        if factor is not None:
            part["color"] = np.asarray(factor, dtype=np.float32) / 255.0
        elif getattr(mat, "diffuse", None) is not None:
            part["color"] = np.asarray(mat.diffuse, dtype=np.float32) / 255.0
        image = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
        if image is not None and vis.uv is not None and len(vis.uv) == len(m.vertices):
            part["image"] = image
            part["uv"] = np.ascontiguousarray(vis.uv, dtype=np.float32)
    elif vis.kind in ("vertex", "face"):
        part["vcolors"] = np.ascontiguousarray(vis.vertex_colors, dtype=np.float32) / 255.0
    return part


# --------------------------------------------------------------------------- OBJ

def load_obj(path):
    """:return: (N, 3, 3) float32 üçgen köşe konumları"""
    verts, tris = [], []
    with open(path, "r", errors="ignore") as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "v":
                verts.append([float(p) for p in parts[1:4]])
            elif parts[0] == "f":
                idx = []
                for tok in parts[1:]:
                    i = int(tok.split("/")[0])
                    idx.append(i - 1 if i > 0 else len(verts) + i)  # negatif indeks desteği
                for k in range(1, len(idx) - 1):                    # fan üçgenleme
                    tris.append((idx[0], idx[k], idx[k + 1]))
    if not verts or not tris:
        raise ValueError(f"{path}: geçerli geometri bulunamadı (v/f satırları yok).")
    v = np.asarray(verts, dtype=np.float32)
    return v[np.asarray(tris, dtype=np.int64)]


def _part_from_triangles(tris):
    """Üçgen soup -> düz gölgeli parça (her üçgen kendi köşeleri ve yüz normaliyle)."""
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    length = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.where(length == 0, 1.0, length)
    return {
        "vertices": np.ascontiguousarray(tris.reshape(-1, 3), dtype=np.float32),
        "normals": np.ascontiguousarray(np.repeat(n, 3, axis=0), dtype=np.float32),
        "faces": np.arange(len(tris) * 3, dtype=np.uint32).reshape(-1, 3),
        "uv": None, "image": None, "vcolors": None,
        "color": np.array([0.8, 0.8, 0.85, 1.0], dtype=np.float32),
    }
