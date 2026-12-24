"""Soru 1 tek başlangıç noktası.
  python main.py                -> bütün aşamalar (bitenler atlanır)
  python main.py --asama test   -> tek aşama
Aşamalar: veri, eda, egit, dondur, test, temsil, xai, hata, bozulma, maliyet, rapor"""
import argparse, copy, json, time
from datetime import datetime
import ortak
from ortak import *
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision
from torchvision.models import resnet18, ResNet18_Weights
from sklearn import metrics as skm
import pet_veri as pv

CFG = json.loads((KOK / "config.json").read_text(encoding="utf-8"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
ORT = torch.tensor(CFG["girdi"]["ort"]).view(1, 3, 1, 1)
STD = torch.tensor(CFG["girdi"]["std"]).view(1, 3, 1, 1)
DENEY = ["1A", "1B", "1C", "1D"]
IRK = pv.IRKLAR
norm = lambda x: (x - ORT.to(x.device)) / STD.to(x.device)


# ------------------------------------------------------------------ veri
def geometri(im, nearest=False):
    """Kısa kenar 256, merkez 224 kırpma. Maske aynı geometriden en yakın komşuyla geçer."""
    from PIL import Image
    w, h = im.size; k = CFG["girdi"]["kisa_kenar"]; c = CFG["girdi"]["kirpma"]
    s = k / min(w, h); W, H = (k, round(h * s)) if w <= h else (round(w * s), k)
    im = im.resize((W, H), Image.NEAREST if nearest else Image.BILINEAR)
    x, y = round((W - c) / 2), round((H - c) / 2)
    return im.crop((x, y, x + c, y + c))


def onbellek():
    p = VERI / "s1_224.npz"
    if not p.exists():
        from PIL import Image
        ids, X, M, kay = [], [], [], []
        for r in pv.kayitlar():
            t = pv.trimap(r["id"])
            m = np.array(geometri(Image.fromarray(t), True))
            X.append(np.array(geometri(pv.goruntu(r["id"])))); M.append(m); ids.append(r["id"])
            h, w = t.shape; s = 256 / min(h, w)
            kay.append(1 - min(1., (m == 1).sum() / max(1, (t == 1).sum() * s * s)))
        np.savez(p, ids=np.array(ids), X=np.stack(X), M=np.stack(M), kay=np.array(kay))
    z = np.load(p)
    assert list(z["ids"]) == [r["id"] for r in pv.kayitlar()]
    return z["X"], z["M"], z["kay"]


class Veri:
    def __init__(self):
        X, self.M, self.kay = onbellek()
        self.X = torch.from_numpy(X).permute(0, 3, 1, 2)
        r = pv.kayitlar()
        self.id = np.array([x["id"] for x in r]); self.y = np.array([x["label"] for x in r]); s = np.array([x["split"] for x in r])
        self.ix = {g: np.where(s == g)[0] for g in ["train", "val", "test"]}
        self.konum = {i: k for k, i in enumerate(self.id)}
        # doldurma rengi: yalnız eğitim grubunun kanal ortalaması
        self.renk = (self.X[self.ix["train"]].double().mean((0, 2, 3)) / 255).float()

    def girdi(self, ix):  # [0,1]
        return self.X[ix].to(DEV).float() / 255


def a_veri():
    pv.hazirla()
    cat = ResNet18_Weights.IMAGENET1K_V1.meta["categories"]
    tablo = [dict(kod=k, irk=IRK[k], indeks=i, beklenen=pv.IMAGENET_ADI[k], agirlik_kategorisi=cat[i], uyusma=cat[i].lower() == pv.IMAGENET_ADI[k].lower())
             for k, i in enumerate(pv.IMAGENET_IDX)]
    assert all(t["uyusma"] for t in tablo), tablo
    jyaz("imagenet_eslesme.json", tablo)
    ortam_kaydi(["torch", "torchvision", "numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "pillow"])
    v = Veri()
    pd.DataFrame(dict(id=v.id, split=[r["split"] for r in pv.kayitlar()], kirpmada_kaybolan_on_plan=v.kay)).to_csv(SONUC / "kirpma_kaybi.csv", index=False)
    jyaz("egitim_kanal_ortalamasi.json", v.renk.numpy())


# ------------------------------------------------------------------ EDA (yalnız eğitim)
def a_eda():
    plt = stil(); v = Veri(); ix = v.ix["train"]; satir = []
    renkler = []
    for i in ix:
        im = np.asarray(pv.goruntu(v.id[i]), np.float32) / 255; t = pv.trimap(v.id[i]); g = im @ np.array([.299, .587, .114], np.float32)
        gecerli = t != 3; bg = im[t == 2]; fg = im[t == 1]
        satir.append(dict(id=v.id[i], irk=IRK[v.y[i]], en=im.shape[1], boy=im.shape[0], en_boy=im.shape[1] / im.shape[0],
                          R=im[..., 0].mean(), G=im[..., 1].mean(), B=im[..., 2].mean(), Rs=im[..., 0].std(), Gs=im[..., 1].std(), Bs=im[..., 2].std(),
                          parlaklik=g.mean(), kontrast=g.std(), on_plan_orani=(t == 1).sum() / gecerli.sum(), kayip=v.kay[i],
                          **{f"ap_{c}": bg[:, k].mean() if len(bg) else np.nan for k, c in enumerate("RGB")},
                          **{f"op_{c}": fg[:, k].mean() for k, c in enumerate("RGB")}))
    d = pd.DataFrame(satir); d.to_csv(SONUC / "eda_egitim.csv", index=False)
    d.groupby("irk", sort=False).mean(numeric_only=True).round(4).to_csv(SONUC / "eda_irk_ozeti.csv")
    say = pd.DataFrame({g: [int((v.y[v.ix[g]] == k).sum()) for k in range(8)] for g in v.ix}, index=IRK); say.to_csv(SONUC / "sinif_sayilari.csv")
    kutu = lambda ax, kol: ax.boxplot([d[d.irk == i][kol].dropna() for i in IRK], orientation="horizontal", widths=.6, patch_artist=True, flierprops=dict(ms=2.5, mec=IKINCIL),
                                      medianprops=dict(color=METIN), boxprops=dict(facecolor="#cce3fd", ec=RENK[0]), whiskerprops=dict(color=RENK[0]), capprops=dict(color=RENK[0]))
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.1))
    b = np.zeros(8)
    for g, c, ad in zip(["train", "val", "test"], RENK, ["eğitim", "doğrulama", "test"]):
        ax[0].barh(IRK, say[g], left=b, color=c, ec="white", lw=1.5, label=ad); b += say[g].values
    ax[0].invert_yaxis(); ax[0].legend(ncol=3, loc="upper center", bbox_to_anchor=(.4, -.18)); ax[0].set_title("Sınıf sayıları (n=1597)"); ax[0].set_xlabel("görüntü"); ax[0].grid(axis="y", visible=False)
    ax[1].scatter(d.en, d.boy, s=9, alpha=.45, color=RENK[0], lw=0); ax[1].set(xlabel="genişlik (px)", ylabel="yükseklik (px)", title="Görüntü boyutu (eğitim, n=638)")
    ax[2].hist(d.en_boy, bins=30, color=RENK[0], ec="white"); ax[2].set(xlabel="en / boy", ylabel="görüntü", title="En-boy oranı (eğitim, n=638)")
    kaydet(fig, "eda_dagilim.png")
    fig, ax = plt.subplots(1, 4, figsize=(11, 3), sharey=True)
    for a, k, t in zip(ax, ["parlaklik", "kontrast", "on_plan_orani", "kayip"], ["Parlaklık (gri ort., [0,1])", "Kontrast (gri std, [0,1])", "Ön plan / geçerli alan", "Kırpmada kaybolan ön plan"]):
        kutu(a, k); a.set_title(t); a.set_yticks(range(1, 9), IRK); a.grid(axis="y", visible=False)
    ax[0].invert_yaxis(); kaydet(fig, "eda_isik.png")
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.9), sharey=True); o = d.groupby("irk").mean(numeric_only=True).loc[IRK]
    for a, on, t in zip(ax, ["", "ap_", "op_"], ["Tüm görüntü", "Arka plan", "Ön plan (hayvan)"]):
        for c, r, mk in zip("RGB", [RENK[7], RENK[2], RENK[0]], "osD"): a.plot(o[on + c], range(8), mk, color=r, ms=6, mec="white", label=c)
        a.set_title(f"{t}: kanal ortalaması"); a.set_xlabel("[0,1] ölçeği"); a.set_yticks(range(8), IRK)
    ax[0].invert_yaxis(); ax[0].legend(); kaydet(fig, "eda_renk.png")
    rng = np.random.default_rng(2026); fig, ax = plt.subplots(8, 4, figsize=(6, 11.5))
    for k in range(8):
        for j, i in enumerate(rng.choice(ix[v.y[ix] == k], 4, replace=False)):
            ax[k, j].imshow(v.X[i].permute(1, 2, 0)); ax[k, j].axis("off")
        ax[k, 0].set_title(IRK[k])
    kaydet(fig, "eda_ornekler.png")
    op = o[["op_R", "op_G", "op_B"]].values
    jyaz("eda_ozet.json", dict(n=len(d), en=[int(d.en.min()), d.en.median(), int(d.en.max())], boy=[int(d.boy.min()), d.boy.median(), int(d.boy.max())],
        en_boy_medyan=d.en_boy.median(), kayip_medyan=d.kayip.median(), kayip_maks=d.kayip.max(), kayip_on=int((d.kayip > .10).sum()),
        on_plan_renk_uzakligi=np.linalg.norm(op[:, None] - op[None], axis=-1), hipotez=CFG["karisma_hipotezi"]))


# ------------------------------------------------------------------ modeller
def kur(deney):
    if deney == "1A":
        m = resnet18(weights=None); m.fc = nn.Linear(512, 8); return m
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    f = nn.Linear(512, 8)
    if deney == "1B":  # 1000 logitin yalnız sekiz satırı: aynı ham logitler
        with torch.no_grad(): f.weight.copy_(m.fc.weight[pv.IMAGENET_IDX]); f.bias.copy_(m.fc.bias[pv.IMAGENET_IDX])
    m.fc = f
    return m


ACIK = {"1A": [""], "1B": [], "1C": ["fc"], "1D": ["layer4", "fc"]}


def dondur_ayar(m, deney):
    for n, p in m.named_parameters(): p.requires_grad = any(n.startswith(a) for a in ACIK[deney])


def egitim_modu(m, deney):
    """Her epoch başında çağrılır; donuk blokların BatchNorm istatistikleri sabit kalır."""
    if deney == "1A": m.train(); return
    m.eval()
    if deney == "1D": m.layer4.train()
    m.fc.train()
    assert not m.bn1.training and not m.layer3.training and m.layer4.training == (deney == "1D")


@torch.no_grad()
def tahmin(m, X, bs=100):
    m.eval(); return torch.cat([m(norm(X[i:i + bs])).double().softmax(1) for i in range(0, len(X), bs)]).cpu().numpy()


mf1 = lambda y, p: skm.f1_score(y, p, average="macro", labels=range(8), zero_division=0)


def egit(deney, tohum, v):
    yol = MODEL / f"{deney}_{tohum}.pt"; kay = f"egitim/{deney}_{tohum}.json"
    if yol.exists() and (SONUC / kay).exists(): return joku(kay)
    tohumla(tohum); m = kur(deney)
    if deney == "1D": m.load_state_dict(torch.load(MODEL / f"1C_{tohum}.pt", weights_only=True))
    m.to(DEV); dondur_ayar(m, deney); E = CFG["egitim"]; D = CFG["deneyler"][deney]
    if deney == "1D": g = [dict(params=m.layer4.parameters(), lr=D["lr_govde"]), dict(params=m.fc.parameters(), lr=D["lr_fc"])]
    else: g = [dict(params=[p for p in m.parameters() if p.requires_grad], lr=D["lr"])]
    opt = torch.optim.AdamW(g, weight_decay=E["agirlik_curumesi"])
    ref = {k: x.detach().clone() for k, x in m.state_dict().items()}
    itr, iva = v.ix["train"], v.ix["val"]; Xt, yt = v.girdi(itr), torch.tensor(v.y[itr], device=DEV); Xv, yv = v.girdi(iva), v.y[iva]
    gen = torch.Generator().manual_seed(tohum); gec = []; en = -1; bek = 0
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.perf_counter()
    p0 = tahmin(m, Xv); bas = dict(val_f1=mf1(yv, p0.argmax(1)), val_kayip=skm.log_loss(yv, p0, labels=range(8)))
    for ep in range(1, E["maks_epoch"] + 1):
        egitim_modu(m, deney); L = 0; P = []; Y = []
        per = torch.randperm(len(Xt), generator=gen)
        for b in per.split(E["batch"]):
            b = b.to(DEV); x = Xt[b]; c = torch.rand(len(b), generator=gen).to(DEV) < CFG["girdi"]["yatay_cevirme_p"]
            x = torch.where(c.view(-1, 1, 1, 1), x.flip(3), x)
            o = m(norm(x)); l = F.cross_entropy(o, yt[b]); opt.zero_grad(set_to_none=True); l.backward(); opt.step()
            L += l.item() * len(b); P.append(o.argmax(1)); Y.append(yt[b])
        pv_ = tahmin(m, Xv); f = mf1(yv, pv_.argmax(1))
        gec.append(dict(epoch=ep, egitim_kayip=L / len(Xt), egitim_f1=mf1(torch.cat(Y).cpu(), torch.cat(P).cpu()), val_kayip=skm.log_loss(yv, pv_, labels=range(8)), val_f1=f))
        if f > en: en, bek, best, enep = f, 0, copy.deepcopy(m.state_dict()), ep
        else: bek += 1
        if bek >= E["sabir"]: break
    torch.cuda.synchronize(); sure = time.perf_counter() - t0
    son = m.state_dict(); fark = lambda k: float((son[k].float() - ref[k].float()).abs().max())
    kanit = {k: fark(k) for k in ["conv1.weight", "bn1.running_mean", "layer3.1.conv2.weight", "layer3.1.bn2.running_mean", "layer4.1.conv2.weight", "layer4.1.bn2.running_mean", "fc.weight"]}
    if deney in ("1C", "1D"): assert all(fark(k) == 0 for k in ref if not any(k.startswith(a) for a in ACIK[deney])), "donuk katman değişti"
    torch.save({k: x.cpu() for k, x in best.items()}, yol)
    r = dict(deney=deney, tohum=tohum, en_iyi_epoch=enep, val_f1=en, epoch_sayisi=len(gec), sure_dk=sure / 60, tepe_bellek_MB=torch.cuda.max_memory_allocated() / 2**20,
             baslangic=bas, dondurma_kaniti=kanit, gecmis=gec, sha256=sha256(yol))
    jyaz(kay, r); print(deney, tohum, f"val F1 {en:.4f} @ {enep}/{len(gec)}  {sure:.0f}s", flush=True); return r


def a_egit():
    v = Veri()
    for d in ["1A", "1C", "1D"]:
        for t in TOHUMLAR: egit(d, t, v)
    tohumla(42); m = kur("1B").to(DEV); torch.save(m.state_dict(), MODEL / "1B.pt")
    p = tahmin(m, v.girdi(v.ix["val"])); f = mf1(v.y[v.ix["val"]], p.argmax(1)); jyaz("egitim/1B.json", dict(deney="1B", val_f1=f)); print("1B val F1", f)
    # parametre ve katman sayımı
    rows = []
    for d in DENEY:
        m = kur(d); dondur_ayar(m, d); top = sum(p.numel() for p in m.parameters()); eg = sum(p.numel() for p in m.parameters() if p.requires_grad)
        rows.append(dict(deney=d, toplam=top, egitilebilir=eg, oran=eg / top))
    conv = [n for n, k in kur("1A").named_modules() if isinstance(k, nn.Conv2d)]; ana = [c for c in conv if "downsample" not in c]
    jyaz("parametreler.json", dict(modeller=rows, ana_yol_evrisim=len(ana), layer4_ana_yol=sum(c.startswith("layer4") for c in ana), projeksiyon=len(conv) - len(ana),
                                   layer4_projeksiyon=sum(c.startswith("layer4") for c in conv if "downsample" in c)))
    # blok boyutları
    bo = []; m = kur("1A").eval(); hs = [k.register_forward_hook(lambda _, __, o, n=n: bo.append(dict(blok=n, cikis=list(o.shape[1:]))))
        for n, k in m.named_children()]
    m(torch.zeros(1, 3, 224, 224)); [h.remove() for h in hs]
    for b in bo: b["parametre"] = sum(p.numel() for p in getattr(m, b["blok"]).parameters())
    jyaz("mimari.json", bo)
    plt = stil(); fig, ax = plt.subplots(2, 3, figsize=(10, 5), sharex=True)
    for j, d in enumerate(["1A", "1C", "1D"]):
        for c, t in zip(RENK, TOHUMLAR):
            g = pd.DataFrame(joku(f"egitim/{d}_{t}.json")["gecmis"])
            for a, k in zip(ax[:, j], ["kayip", "f1"]):
                a.plot(g.epoch, g["egitim_" + k], "--", color=c, lw=1.1, alpha=.8, label=f"{t} eğitim"); a.plot(g.epoch, g["val_" + k], color=c, label=f"{t} doğrulama")
        ax[0, j].set_title(d); ax[1, j].set_xlabel("epoch")
    ax[0, 0].set_ylabel("çapraz entropi"); ax[1, 0].set_ylabel("makro F1"); ax[0, 0].legend(ncol=1, fontsize=7); kaydet(fig, "egriler.png")


def ortanca(d): return None if d == "1B" else joku("test_plani.json")["ortanca_tohum"][d]


def yukle(d, t=None):
    m = kur(d); m.load_state_dict(torch.load(MODEL / (f"{d}.pt" if d == "1B" else f"{d}_{t}.pt"), weights_only=True)); return m.to(DEV).eval()


def a_dondur():
    """Testten önce ayar, ağırlık ve inceleme örneklerini tarihli kayda bağlar."""
    if (SONUC / "test_plani.json").exists(): return print("test planı zaten sabit")
    e = {d: {t: joku(f"egitim/{d}_{t}.json")["val_f1"] for t in TOHUMLAR} for d in ["1A", "1C", "1D"]}
    jyaz("test_plani.json", dict(tarih=datetime.now().isoformat(timespec="seconds"), config=CFG, config_sha256=sha256(KOK / "config.json"), main_sha256=sha256(KOK / "main.py"),
        split_sha256=sha256(SONUC / "split.csv"), agirlik_sha256={p.name: sha256(p) for p in sorted(MODEL.glob("*.pt"))}, val_f1=e,
        ortanca_tohum={d: ortanca_tohum(e[d]) for d in e}, xai_ornekleri=pv.secili_test(10), ana_olcut="makro F1"))
    print("test planı sabitlendi")


def kilit():
    """Test aşamalarına yalnız sabitlenmiş ayar, bölünme ve ağırlıklarla izin verir."""
    p = joku("test_plani.json"); assert p["config_sha256"] == sha256(KOK / "config.json") and p["split_sha256"] == sha256(SONUC / "split.csv")
    for k, h in p["agirlik_sha256"].items(): assert sha256(MODEL / k) == h, k
    return p


# ------------------------------------------------------------------ test
def ece(y, P, n=10):
    g, dg = P.max(1), P.argmax(1) == y; kutu = np.minimum((g * n).astype(int), n - 1); e = 0; r = []
    for b in range(n):
        s = kutu == b
        if s.any(): e += s.mean() * abs(dg[s].mean() - g[s].mean()); r.append(dict(kutu=b, n=int(s.sum()), dogruluk=dg[s].mean(), guven=g[s].mean()))
    return e, r


def olcumler(y, P):
    p = P.argmax(1); e, r = ece(y, P, CFG["ece_kutu"]); k, d, f, _ = skm.precision_recall_fscore_support(y, p, labels=range(8), zero_division=0)
    return dict(makro_f1=f.mean(), dogruluk=(p == y).mean(), dengeli_dogruluk=d.mean(), makro_kesinlik=k.mean(), makro_duyarlilik=d.mean(),
                roc_auc=skm.roc_auc_score(np.eye(8)[y], P, average="macro"), ece=e, guven_kutulari=r, sinif_f1=f, sinif_kesinlik=k, sinif_duyarlilik=d,
                karisiklik=skm.confusion_matrix(y, p, labels=range(8)), tahmin_edilmeyen=[IRK[i] for i in range(8) if not (p == i).any()])


def kosular(): return [(d, t) for d in DENEY for t in ([None] if d == "1B" else TOHUMLAR)]


def a_test():
    kilit(); v = Veri(); ix = v.ix["test"]; X = v.girdi(ix); y = v.y[ix]; M = []; T = []; Ps = {}
    for d, t in kosular():
        P = tahmin(yukle(d, t), X); Ps[d, t] = P; M.append(dict(deney=d, tohum=t, **olcumler(y, P)))
        T.append(pd.DataFrame(dict(id=v.id[ix], deney=d, tohum=t if t else "deterministik", gercek=y, tahmin=P.argmax(1), **{f"p_{IRK[k]}": P[:, k] for k in range(8)})))
        print(d, t, f"F1 {M[-1]['makro_f1']:.4f} ECE {M[-1]['ece']:.4f}")
    T = pd.concat(T); f = SONUC / "tahminler_test.csv"
    if f.exists(): T.to_csv(SONUC / "tahminler_test_tekrar.csv", index=False)
    else: T.to_csv(f, index=False)
    jyaz("test_metrikleri.json", M)
    oz = {d: {k: (ozet([m[k] for m in M if m["deney"] == d]) if d != "1B" else dict(n=1, ortalama=[m[k] for m in M if m["deney"] == d][0])) for k in
              ["makro_f1", "dogruluk", "dengeli_dogruluk", "makro_kesinlik", "makro_duyarlilik", "roc_auc", "ece"]} for d in DENEY}
    jyaz("test_ozet.json", oz)
    # eşli önyükleme: ortanca koşular arasındaki F1 farkı
    rng = np.random.default_rng(2026); med = {d: Ps[d, ortanca(d)].argmax(1) for d in DENEY}; bo = {}
    for a, b in [("1D", "1C"), ("1D", "1B"), ("1C", "1B"), ("1C", "1A")]:
        f = [mf1(y[s], med[a][s]) - mf1(y[s], med[b][s]) for s in rng.integers(0, len(y), (2000, len(y)))]
        bo[f"{a}-{b}"] = dict(fark=mf1(y, med[a]) - mf1(y, med[b]), ga95=np.percentile(f, [2.5, 97.5]))
    jyaz("onyukleme.json", bo)
    plt = stil(); fig, ax = plt.subplots(1, 4, figsize=(12, 3.6)); mm = {(m["deney"], m["tohum"]): m for m in M}; kis = [i[:10] for i in IRK]
    for a, d in zip(ax, DENEY):
        isi_tablosu(a, mm[d, ortanca(d)]["karisiklik"], kis if d == "1A" else [""] * 8, kis, "{:.0f}", vmin=0, vmax=100); a.set_title(f"{d} (n=799)"); a.set_xlabel("tahmin")
    ax[0].set_ylabel("gerçek"); kaydet(fig, "karisiklik.png")
    fig, ax = plt.subplots(1, 4, figsize=(11, 2.9), sharey=True)
    for a, d in zip(ax, DENEY):
        g = pd.DataFrame(mm[d, ortanca(d)]["guven_kutulari"]); a.plot([0, 1], [0, 1], color=GRI, lw=1); a.plot(g.guven, g.dogruluk, "-", color=RENK[0]); a.scatter(g.guven, g.dogruluk, s=15 + g.n / 3, color=RENK[0], ec="white", zorder=3)
        a.set(title=f"{d}  ECE={mm[d, ortanca(d)]['ece']:.3f}", xlabel="ortalama güven", xlim=(0, 1.03), ylim=(0, 1.03))
    ax[0].set_ylabel("doğruluk (n=799)"); kaydet(fig, "kalibrasyon.png")


# ------------------------------------------------------------------ 512 boyutlu temsil
@torch.no_grad()
def ozellik(m, X):
    f = nn.Sequential(*list(m.children())[:-1], nn.Flatten()).eval(); return torch.cat([f(norm(X[i:i + 100])) for i in range(0, len(X), 100)]).cpu().numpy()


def a_temsil():
    kilit(); from sklearn.decomposition import PCA; from sklearn.manifold import TSNE; from scipy.spatial.distance import cdist
    v = Veri(); y = v.y[v.ix["test"]]; Z = {}; out = {}; plt = stil(); C = CFG["temsil"]
    fig, ax = plt.subplots(2, 4, figsize=(11, 5.8)); fig2, ax2 = plt.subplots(1, 4, figsize=(12, 3.6)); mk = "osD^vP*X"
    for j, d in enumerate(DENEY):
        m = yukle(d, ortanca(d)); tr, te = ozellik(m, v.girdi(v.ix["train"])), ozellik(m, v.girdi(v.ix["test"])); Z[d] = np.vstack([tr, te])
        np.savez_compressed(SONUC / f"ozellik512_{d}.npz", egitim=tr, test=te, egitim_id=v.id[v.ix["train"]], test_id=v.id[v.ix["test"]])
        pca = PCA(2, random_state=0).fit(tr); p = pca.transform(te); L = te / np.linalg.norm(te, axis=1, keepdims=True); D = cdist(L, L); ayni = y[:, None] == y[None]
        ts = TSNE(2, perplexity=C["tsne_perplexity"], init=C["tsne_init"], random_state=C["tsne_tohum"]).fit_transform(L)
        cen = np.stack([L[y == k].mean(0) for k in range(8)]); cen /= np.linalg.norm(cen, axis=1, keepdims=True); cos = cen @ cen.T
        ic, ar = D[ayni & ~np.eye(len(y), dtype=bool)].mean(), D[~ayni].mean(); u = np.triu(cos, 1); a, b = np.unravel_index(u.argmax(), u.shape)
        out[d] = dict(pca_varyans=pca.explained_variance_ratio_, siluet=skm.silhouette_score(L, y), sinif_ici=ic, siniflar_arasi=ar, oran=ar / ic, merkez_kosinus=cos, en_yakin=[IRK[a], IRK[b], cos[a, b]])
        for k in range(8):
            for a_, q in ((ax[0, j], p), (ax[1, j], ts)): a_.scatter(*q[y == k].T, s=9, marker=mk[k], color=RENK[k], lw=0, alpha=.75, label=IRK[k])
        ax[0, j].set_title(f"{d} PCA (%{100 * pca.explained_variance_ratio_.sum():.1f} varyans)"); ax[1, j].set_title(f"{d} t-SNE"); ax[1, j].set_xticks([]); ax[1, j].set_yticks([])
        isi_tablosu(ax2[j], cos, [i[:10] for i in IRK] if j == 0 else [""] * 8, [i[:10] for i in IRK], vmin=0, vmax=1); ax2[j].set_title(f"{d} merkez kosinüsü")
    h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="outside lower center", ncol=8, markerscale=2); kaydet(fig, "temsil.png"); kaydet(fig2, "merkez_kosinus.png")
    out["1B_1C_en_buyuk_mutlak_fark"] = float(np.abs(Z["1B"] - Z["1C"]).max()); jyaz("temsil.json", out); print({d: round(out[d]["siluet"], 3) for d in DENEY}, out["1B_1C_en_buyuk_mutlak_fark"])


# ------------------------------------------------------------------ XAI
def gradcam(m, x, y):
    """Son layer4 bloğu, gerçek sınıfın softmax öncesi skoru. Çıkış: [N,224,224], negatifler sıfır."""
    tut = {}; h = m.layer4[-1].register_forward_hook(lambda _, __, o: tut.update(A=o)); x = norm(x).detach().requires_grad_(True)
    s = m(x).gather(1, y.view(-1, 1)).sum(); g, = torch.autograd.grad(s, tut["A"]); h.remove()
    c = F.relu((g.mean((2, 3), keepdim=True) * tut["A"]).sum(1, keepdim=True)); return F.interpolate(c, 224, mode="bilinear", align_corners=False)[:, 0].detach()


@torch.no_grad()
def olas(m, x): return m(norm(x)).softmax(1)


def a_xai():
    pl = kilit(); X = CFG["xai"]; v = Veri(); ids = pl["xai_ornekleri"]; ix = np.array([v.konum[i] for i in ids]); x = v.girdi(ix); y = torch.tensor(v.y[ix], device=DEV); n = len(ix)
    M = torch.tensor(v.M[ix], device=DEV); op, ap, be = M == 1, M == 2, M == 3; renk = v.renk.to(DEV).view(1, 3, 1, 1)
    kapat = lambda a, mas: torch.where(mas[:, None], renk, a); rng = np.random.default_rng(X["ornek_tohumu"]); kay = rng.integers(56, 168, (X["rastgele_tekrar"], n, 2)); satir = []; H = {}; K = {}; ar = torch.arange(n)
    for d in DENEY:
        m = yukle(d, ortanca(d)); P = olas(m, x); p = P[ar, y]; h = gradcam(m, x, y); H[d] = h.cpu().numpy(); gec = ~be
        E = lambda q: ((q * op).sum((1, 2)) / (q * gec).sum((1, 2)).where((q * gec).sum((1, 2)) > 0, torch.nan)); alan = op.sum((1, 2)) / gec.sum((1, 2)); e = E(h)
        k = torch.zeros(n, 8, 8, device=DEV); w = X["pencere"]
        for a in range(8):
            for b in range(8):
                z = x.clone(); z[:, :, a * w:(a + 1) * w, b * w:(b + 1) * w] = renk; k[:, a, b] = p - olas(m, z)[ar, y]
        K[d] = k.cpu().numpy(); kb = F.interpolate(k.clamp(min=0)[:, None], 224, mode="nearest")[:, 0]; ek = E(kb)
        q = int(X["ust_pay"] * 224 * 224); ust = torch.zeros(n, 224 * 224, dtype=torch.bool, device=DEV); ust.scatter_(1, h.flatten(1).topk(q).indices, True); ust = ust.view(n, 224, 224)
        d_ust = p - olas(m, kapat(x, ust))[ar, y]
        d_ras = torch.stack([p - olas(m, kapat(x, torch.stack([ust[i].roll(tuple(int(s) for s in kay[r, i]), (0, 1)) for i in range(n)])))[ar, y] for r in range(len(kay))]).mean(0)
        Ph, Pa = olas(m, kapat(x, ~op)), olas(m, kapat(x, ~ap)); tan = (h * gec).sum((1, 2)) > 0
        satir.append(pd.DataFrame({k_: (t.cpu().numpy() if torch.is_tensor(t) else t) for k_, t in dict(id=ids, deney=d, tohum=ortanca(d) or "deterministik", gercek=y, tahmin=P.argmax(1), guven=P.max(1).values, p_gercek=p,
            cam_tanimli=tan, E=e, nesne_orani=alan, odak_farki=e - alan, kapatma_odak_farki=ek - alan, dusus_ust15=d_ust, dusus_rastgele=d_ras, kapatma_maks_dusus=k.amax((1, 2)),
            p_yalniz_hayvan=Ph[ar, y], p_yalniz_arka_plan=Pa[ar, y], tahmin_hayvan=Ph.argmax(1), tahmin_arka_plan=Pa.argmax(1)).items()}))
    d_ = pd.concat(satir); d_.to_csv(SONUC / "xai_olcumleri.csv", index=False); np.savez_compressed(SONUC / "xai_haritalari.npz", ids=np.array(ids), **{f"cam_{d}": H[d].astype(np.float16) for d in DENEY}, **{f"kapatma_{d}": K[d] for d in DENEY})
    from scipy.stats import wilcoxon; oz = {}
    for d in DENEY:
        g = d_[d_.deney == d]; w = lambda a: float(wilcoxon(a.dropna()).pvalue)
        oz[d] = dict(n=len(g), tanimsiz=int((~g.cam_tanimli).sum()), dogruluk=(g.gercek == g.tahmin).mean(), p_temiz=g.p_gercek.mean(), E=g.E.mean(), nesne_orani=g.nesne_orani.mean(), odak_farki=g.odak_farki.mean(), odak_std=g.odak_farki.std(), odak_pozitif=(g.odak_farki > 0).mean(), odak_p=w(g.odak_farki),
            kapatma_odak_farki=g.kapatma_odak_farki.mean(), dusus_ust15=g.dusus_ust15.mean(), dusus_rastgele=g.dusus_rastgele.mean(), dusus_p=w(g.dusus_ust15 - g.dusus_rastgele),
            hayvan_degisim=(g.p_yalniz_hayvan - g.p_gercek).mean(), arka_plan_degisim=(g.p_yalniz_arka_plan - g.p_gercek).mean(), dogruluk_hayvan=(g.tahmin_hayvan == g.gercek).mean(), dogruluk_arka_plan=(g.tahmin_arka_plan == g.gercek).mean())
    jyaz("xai_ozet.json", oz); print(pd.DataFrame(oz).round(3).to_string())
    plt = stil(); img = x.permute(0, 2, 3, 1).cpu().numpy(); s80 = list(range(0, 80, 10))
    fig, ax = plt.subplots(5, 8, figsize=(11, 7.2))
    for j, i in enumerate(s80):
        ax[0, j].imshow(img[i]); ax[0, j].set_title(IRK[j], fontsize=8)
        for r, d in enumerate(DENEY): ax[r + 1, j].imshow(img[i]); ax[r + 1, j].imshow(H[d][i], cmap="inferno", alpha=.5); g = d_[d_.deney == d].iloc[i]; ax[r + 1, j].set_title(f"{d} p={g.p_gercek:.2f}", fontsize=7, fontweight="normal")
    [a.axis("off") for a in ax.flat]; kaydet(fig, "gradcam.png")
    # ara katmanlar
    for d in ["1A", "1D"]:
        m = yukle(d, ortanca(d)); t = {}; hs = [getattr(m, l).register_forward_hook(lambda _, __, o, l=l: t.update({l: o.detach().cpu().numpy()})) for l in ["layer1", "layer2", "layer4"]]; olas(m, x[[0, 40]]); [h.remove() for h in hs]
        fig, ax = plt.subplots(2, 13, figsize=(13, 2.4))
        for r, i in enumerate([0, 40]):
            ax[r, 0].imshow(img[i])
            for a, l in enumerate(["layer1", "layer2", "layer4"]):
                for c in range(4): ax[r, 1 + 4 * a + c].imshow(t[l][r, c], cmap="viridis"); ax[0, 1 + 4 * a + c].set_title(f"{l}\nk{c} {t[l].shape[2]}×{t[l].shape[3]}", fontsize=7)
        [a.axis("off") for a in ax.flat]; kaydet(fig, f"ara_katman_{d}.png")


def a_hata():
    """1D doğru/yanlış örnekler. Doğrular 80'lik alt kümeden, yanlışlar tüm testten: her ikisinde en yüksek güvenli üç tahmin."""
    pl = kilit(); plt = stil(); X = CFG["xai"]; v = Veri(); t = pd.read_csv(SONUC / "tahminler_test.csv"); t = t[(t.deney == "1D") & (t.tohum.astype(str) == str(ortanca("1D")))].copy(); t["guven"] = t[[f"p_{i}" for i in IRK]].max(axis=1); t = t.sort_values("guven", ascending=False)
    do, ya = t[(t.gercek == t.tahmin) & t.id.isin(pl["xai_ornekleri"])].head(3), t[t.gercek != t.tahmin].head(3); g = pd.concat([do, ya]); ix = np.array([v.konum[i] for i in g.id]); n = len(ix); x = v.girdi(ix); y = torch.tensor(v.y[ix], device=DEV); m = yukle("1D", ortanca("1D")); ar = torch.arange(n); p = olas(m, x)[ar, y]; pt = olas(m, x).argmax(1)
    H = gradcam(m, x, y); Ht = gradcam(m, x, pt); renk = v.renk.to(DEV).view(1, 3, 1, 1); w = X["pencere"]; k = np.zeros((n, 8, 8)); M = torch.tensor(v.M[ix], device=DEV); op, ge = M == 1, M != 3; od = lambda h: ((h * op).sum((1, 2)) / (h * ge).sum((1, 2)) - op.sum((1, 2)) / ge.sum((1, 2))).cpu().numpy()
    for a in range(8):
        for b in range(8): z = x.clone(); z[:, :, a * w:(a + 1) * w, b * w:(b + 1) * w] = renk; k[:, a, b] = (p - olas(m, z)[ar, y]).cpu().numpy()
    g = g.assign(p_gercek=p.cpu().numpy(), odak_gercek=od(H), odak_tahmin=od(Ht), kapatma_maks_dusus=k.max((1, 2)), kapatma_maks_artis=-k.min((1, 2))); jyaz("hata_ornekleri.json", g.to_dict("records")); print(g[["id", "gercek", "tahmin", "guven", "p_gercek", "odak_gercek", "odak_tahmin", "kapatma_maks_dusus", "kapatma_maks_artis"]].round(3).to_string())
    img = x.permute(0, 2, 3, 1).cpu().numpy(); vm = max(.05, np.abs(k).max()); fig, ax = plt.subplots(4, n, figsize=(11, 8.2))
    for j, r in enumerate(g.itertuples()):
        ax[0, j].imshow(img[j]); ax[0, j].set_title(f"{'DOĞRU' if r.gercek == r.tahmin else 'YANLIŞ'}\ngerçek {IRK[r.gercek]}\ntahmin {IRK[r.tahmin]} {r.guven:.2f}", fontsize=8)
        for s, h, o, ad in [(1, H, r.odak_gercek, "gerçek"), (2, Ht, r.odak_tahmin, "tahmin")]: ax[s, j].imshow(img[j]); ax[s, j].imshow(h[j].cpu().numpy(), cmap="inferno", alpha=.5); ax[s, j].set_title(f"CAM ({ad}) odak {o:+.2f}", fontsize=8)
        ax[3, j].imshow(img[j]); im = ax[3, j].imshow(k[j], cmap="RdBu_r", vmin=-vm, vmax=vm, alpha=.6, extent=(0, 224, 224, 0)); ax[3, j].set_title(f"kapatma: {r.kapatma_maks_dusus:.2f} / {-r.kapatma_maks_artis:.2f}", fontsize=8)
    [a.axis("off") for a in ax.flat]; fig.colorbar(im, ax=ax[3, :], shrink=.8, label="p(gerçek) düşüşü"); kaydet(fig, "hata_ornekleri.png")


# ------------------------------------------------------------------ bozulmalar
def bozulmalar(x, renk):
    from torchvision.transforms import v2; B = CFG["bozulma"]; g = torch.Generator().manual_seed(B["tohum"]); n = len(x); x = x.cpu(); out = {}
    for s in B["gurultu_std"]: out["Gauss gürültüsü", f"σ={s}"] = (x + s * torch.randn(x.shape, generator=g)).clamp(0, 1)
    for k, s in B["bulaniklik"]: out["Bulanıklık", f"{k}×{k}, σ={s}"] = v2.functional.gaussian_blur(x, [k, k], [s, s])
    for s in B["parlaklik"]: out["Parlaklık", f"×{s}"] = (x * s).clamp(0, 1)
    for s in B["kontrast"]: o = x.mean((1, 2, 3), keepdim=True); out["Kontrast", f"×{s}"] = ((x - o) * s + o).clamp(0, 1)
    for a in B["dondurme"]: out["Döndürme", f"{a:+d}°"] = v2.functional.rotate(x, a, interpolation=v2.InterpolationMode.BILINEAR, fill=renk.tolist())
    kon = {}
    for a in B["kapanma_alan"]:
        k = round((a * 224 * 224) ** .5); z = x.clone(); yx = torch.randint(0, 224 - k + 1, (n, 2), generator=g); kon[str(a)] = dict(kenar=k, konum=yx.tolist())
        for i, (p, q) in enumerate(yx.tolist()): z[i, :, p:p + k, q:q + k] = renk.view(3, 1, 1)
        out["Kapanma", f"%{round(a * 100)}"] = z
    return out, kon


def a_bozulma():
    pl = kilit(); v = Veri(); ids = pl["xai_ornekleri"]; ix = [v.konum[i] for i in ids]; x = v.girdi(ix); y = v.y[ix]; B, kon = bozulmalar(x, v.renk); jyaz("bozulma_parametreleri.json", dict(ayar=CFG["bozulma"], kapanma=kon)); S, T = [], []
    for d in DENEY:
        m = yukle(d, ortanca(d)); t = mf1(y, tahmin(m, x).argmax(1))
        for (a, s), z in {("Temiz", "-"): x, **B}.items():
            P = tahmin(m, z.to(DEV)); f = mf1(y, P.argmax(1)); S.append(dict(deney=d, tohum=ortanca(d), aile=a, duzey=s, makro_f1=f, temiz_f1=t, dusus_yp=100 * (t - f)))
            T.append(pd.DataFrame(dict(id=ids, deney=d, tohum=ortanca(d) or "deterministik", aile=a, duzey=s, gercek=y, tahmin=P.argmax(1), **{f"p_{IRK[k]}": P[:, k] for k in range(8)})))
    s = pd.DataFrame(S); s.to_csv(SONUC / "bozulma.csv", index=False); pd.concat(T).to_csv(SONUC / "bozulma_tahminleri.csv", index=False)
    q = s[s.aile != "Temiz"]; tb = q.assign(k=q.aile + " " + q.duzey).pivot(index="deney", columns="k", values="dusus_yp")[(q.aile + " " + q.duzey).unique()]; print(tb.T.round(1).to_string())
    plt = stil(); fig, ax = plt.subplots(figsize=(10, 2.7)); vm = np.abs(tb.values).max(); im = isi_tablosu(ax, tb, DENEY, tb.columns, "{:+.1f}", cmap="RdBu_r", vmin=-vm, vmax=vm); ax.set_title("Makro F1 düşüşü (yüzde puan, n=80; pozitif = kayıp)"); kaydet(fig, "bozulma.png")
    fig, ax = plt.subplots(1, 13, figsize=(14, 1.7)); 
    for a, (k, z) in zip(ax, [(("Temiz", ""), x), *B.items()]): a.imshow(z[40].permute(1, 2, 0).cpu()); a.set_title(f"{k[0]}\n{k[1]}", fontsize=6.5); a.axis("off")
    kaydet(fig, "bozulma_ornek.png")


def a_maliyet():
    v = Veri(); R = []; torch.use_deterministic_algorithms(False)
    for d in DENEY:
        m = yukle(d, ortanca(d)); r = dict(deney=d, model_MB=(MODEL / (f"{d}.pt" if d == "1B" else f"{d}_{ortanca(d)}.pt")).stat().st_size / 2**20)
        for b in [1, 32]:
            x = norm(v.girdi(v.ix["val"][:b])); torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode(): md, p95 = gecikme(lambda: m(x))
            r.update({f"b{b}_medyan_ms": md, f"b{b}_p95_ms": p95, f"b{b}_ms_ornek": md / b, f"b{b}_tepe_MB": torch.cuda.max_memory_allocated() / 2**20})
        if d != "1B":
            e = [joku(f"egitim/{d}_{t}.json") for t in TOHUMLAR]; r.update(egitim_dk=np.mean([q["sure_dk"] for q in e]), egitim_tepe_MB=max(q["tepe_bellek_MB"] for q in e))
        R.append(r)
    R[3]["egitim_dk_1C_dahil"] = R[3]["egitim_dk"] + R[2]["egitim_dk"]; pd.DataFrame(R).to_csv(SONUC / "maliyet.csv", index=False); print(pd.DataFrame(R).round(2).to_string())


def a_rapor():
    import rapor; rapor.uret()


ASAMA = dict(veri=a_veri, eda=a_eda, egit=a_egit, dondur=a_dondur, test=a_test, temsil=a_temsil, xai=a_xai, hata=a_hata, bozulma=a_bozulma, maliyet=a_maliyet, rapor=a_rapor)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--asama", nargs="*", choices=list(ASAMA)); a = ap.parse_args()
    for k in a.asama or ASAMA: print(f"== {k}", flush=True); tohumla(42); ASAMA[k]()
