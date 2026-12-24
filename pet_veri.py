"""Soru 1 ve 2 ortak veri hazırlama. Bölünme ve kopya taraması, dersin Veri_Sizintisi_Kontrol.ipynb
defterindeki yöntemi izler (pet_split, audit_images, similar işlevleri oradan uyarlanmıştır)."""
import csv, hashlib, itertools, shutil, tarfile, urllib.request
from pathlib import Path
import numpy as np
from PIL import Image
from ortak import VERI, SONUC, jyaz, sha256

IRKLAR = ["Persian", "Siamese", "beagle", "chihuahua", "pug", "samoyed", "pomeranian", "great_pyrenees"]
IMAGENET_ADI = ["Persian cat", "Siamese cat", "beagle", "Chihuahua", "pug", "Samoyed", "Pomeranian", "Great Pyrenees"]
IMAGENET_IDX = [283, 284, 162, 151, 254, 258, 259, 257]
URL = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/"
KOPYA = {"great_pyrenees_173": "testteki great_pyrenees_89 ile aynı fotoğraf (test korunur)"}


def indir():
    VERI.mkdir(parents=True, exist_ok=True)
    for k in ["images", "annotations"]:
        if (VERI / k).is_dir(): continue
        p = VERI / (k + ".tar.gz")
        if not p.exists():
            print("indiriliyor", p.name); urllib.request.urlretrieve(URL + p.name, p)
        with tarfile.open(p) as tar:
            for it in tar:
                q = Path(it.name)
                if not it.isfile() or q.parts[0] != k or ".." in q.parts or q.is_absolute() or q.name.startswith("._"): continue
                h = VERI / q; h.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(it) as s, h.open("wb") as d: shutil.copyfileobj(s, d)


def _yaz(ad, rows, alan):
    with (SONUC / ad).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=alan); w.writeheader(); w.writerows(rows)


def bolunme():
    """trainval -> ırk başına ilk 20 doğrulama (rng 2026), kalan eğitim; test.txt -> test."""
    rec = []
    for part in ["trainval", "test"]:
        ids = [s.split()[0] for s in (VERI / "annotations" / f"{part}.txt").read_text().splitlines() if s.strip() and s[0] != "#"]
        for kod, irk in enumerate(IRKLAR):
            havuz = sorted(i for i in ids if i.rsplit("_", 1)[0] == irk)
            np.random.default_rng(2026).shuffle(havuz)
            for k, i in enumerate(havuz):
                if i == "Persian_259": continue
                rec.append(dict(id=i, breed=irk, label=kod, split="test" if part == "test" else ("val" if k < 20 else "train"),
                                mask=f"annotations/trimaps/{i}.png"))
    assert len({r["id"] for r in rec}) == len(rec)
    say = [sum(r["split"] == s for r in rec) for s in ["train", "val", "test"]]
    assert say == [639, 160, 799], say
    return rec


def kopya_tara(rows):
    """Aynı ve farklı gruplardaki tüm çiftler: SHA-256 (piksel), pHash <= 6, küçük resim korelasyonu >= 0.94 (ayna dahil)."""
    from scipy.fft import dctn
    oz, vec = [], []
    for r in rows:
        with Image.open(VERI / "images" / (r["id"] + ".jpg")) as p, Image.open(VERI / r["mask"]) as m:
            assert p.size == m.size and 1 in np.unique(np.asarray(m)), r["id"]
            p = p.convert("RGB")
            sha = hashlib.sha256(str(p.size).encode() + p.tobytes()).hexdigest()
            d = dctn(np.asarray(p.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=float), norm="ortho")[:8, :8].flatten()[1:]
            oz.append((sha, int("".join(map(str, (d > np.median(d)).astype(int))), 2)))
            vec.append(np.array(p.convert("L").resize((32, 32)), dtype=np.float32))
    n = len(rows); M = np.array(vec).reshape(n, -1)
    M -= M.mean(1, keepdims=True); M /= np.maximum(1e-7, np.linalg.norm(M, axis=1, keepdims=True))
    S = np.maximum(M @ M.T, M @ M.reshape(-1, 32, 32)[:, :, ::-1].reshape(n, -1).T)
    ad = []
    for i, j in itertools.combinations(range(n), 2):
        d = (oz[i][1] ^ oz[j][1]).bit_count(); e = oz[i][0] == oz[j][0]
        if e or d <= 6 or S[i, j] >= .94:
            a, b = rows[i], rows[j]
            ad.append(dict(id1=a["id"], grup1=a["split"], id2=b["id"], grup2=b["split"], tam_kopya=e, phash_uzaklik=d,
                           korelasyon=round(float(S[i, j]), 4), gruplar_arasi=a["split"] != b["split"]))
    return ad


def hazirla():
    indir()
    rows = bolunme(); alan = list(rows[0])
    _yaz("split_initial.csv", rows, alan)
    ad = kopya_tara(rows)
    _yaz("kopya_adaylari.csv", ad, ["id1", "grup1", "id2", "grup2", "tam_kopya", "phash_uzaklik", "korelasyon", "gruplar_arasi"])
    kalan = [a for a in ad if a["gruplar_arasi"] and not {a["id1"], a["id2"]} & (set(KOPYA) | INCELENDI)]
    if kalan: raise SystemExit(f"Gruplar arası yeni kopya adayı, görsel kontrol gerekli: {kalan}")
    temiz = [r for r in rows if r["id"] not in KOPYA]
    say = {s: sum(r["split"] == s for r in temiz) for s in ["train", "val", "test"]}
    assert list(say.values()) == [638, 160, 799], say
    _yaz("split.csv", temiz, alan)
    jyaz("veri_kaydi.json", dict(sayilar=say, haric={"Persian_259": "trimap ön planı boş", **KOPYA}, bolme_tohumu=2026,
                                 aday_cift=len(ad), gruplar_arasi_aday=sum(a["gruplar_arasi"] for a in ad),
                                 arsiv_sha256={k: sha256(VERI / f"{k}.tar.gz") for k in ["images", "annotations"] if (VERI / f"{k}.tar.gz").exists()},
                                 split_sha256=sha256(SONUC / "split.csv")))
    print("bölünme", say, "| aday çift", len(ad))
    return temiz


INCELENDI = set()


def kayitlar(split=None):
    with (SONUC / "split.csv").open(encoding="utf-8") as f:
        r = [dict(x, label=int(x["label"])) for x in csv.DictReader(f)]
    return [x for x in r if split is None or x["split"] == split]


def goruntu(i):
    with Image.open(VERI / "images" / f"{i}.jpg") as p: return p.convert("RGB")


def trimap(i):
    with Image.open(VERI / "annotations/trimaps" / f"{i}.png") as p: return np.array(p)


def secili_test(n, tohum=2026):
    """Irk başına n test kimliği (tohum 2026). Soru 1 ve 2 aynı 80 örneği kullanır."""
    rng = np.random.default_rng(tohum); out = []
    for k in range(8):
        ids = sorted(r["id"] for r in kayitlar("test") if r["label"] == k)
        out += sorted(rng.choice(ids, n, replace=False).tolist())
    return out
