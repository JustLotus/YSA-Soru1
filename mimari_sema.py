"""ResNet-18 blok şeması (figures/mimari_semasi.png). Boyutlar results/mimari.json dosyasından okunur."""
from ortak import *

BOYA = {"eğitilir": (RENK[0], "white"), "donuk": ("#e7e7e7", METIN)}
# (blok, dondurma anahtarı, görünen ad); None: parametresiz işlem
SUTUN = [("girdi", None, "girdi"), ("conv1", "conv1", "conv1\nbn1\nrelu"), ("maxpool", None, "maxpool"), ("layer1", "layer1", "layer1"), ("layer2", "layer2", "layer2"),
         ("layer3", "layer3", "layer3"), ("layer4", "layer4", "layer4"), ("avgpool", None, "avgpool"), ("fc", "fc", "fc")]
ACIK = {"1A": {"conv1", "layer1", "layer2", "layer3", "layer4", "fc"}, "1B": set(), "1C": {"fc"}, "1D": {"layer4", "fc"}}
ALT = {"1A": "sıfırdan", "1B": "hazır ağ, 8 logit", "1C": "yalnız yeni fc", "1D": "layer4 + fc"}


def ciz():
    plt = stil(); from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    cik = {b["blok"]: b["cikis"] for b in joku("mimari.json")}; cik["girdi"] = [3, 224, 224]
    fig, ax = plt.subplots(figsize=(9.4, 4.5)); ax.set_axis_off(); ax.grid(False)
    gen = [.82, .82, .92, 1.5, 1.5, 1.5, 1.5, .88, .62]; ara = .24; x = [0.]
    for g in gen[:-1]: x.append(x[-1] + g + ara)
    son = x[-1] + gen[-1]; y0, h = 2.75, 1.0; orta = y0 + h / 2
    kutu = lambda a, b, w, y, fc, ec=GRI: ax.add_patch(FancyBboxPatch((a, b), w, y, boxstyle="round,pad=0,rounding_size=.05", fc=fc, ec=ec, lw=.9))
    ok = lambda a, b, **k: ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", shrinkA=0, shrinkB=0, **{"mutation_scale": 7, "color": IKINCIL, "lw": 1, **k}))
    for j, (blok, _, ad) in enumerate(SUTUN):
        a, w = x[j], gen[j]; m = a + w / 2; artik = blok.startswith("layer")
        if j: ok((x[j - 1] + gen[j - 1], orta), (a, orta))
        kutu(a, y0, w, h, "white" if artik else "#f5f5f5", IKINCIL if artik else GRI)
        if artik:  # iki artık blok: ana yol 3x3 + 3x3, üstten kısayol
            for r in range(2):
                p = a + .10 + r * .68; proj = r == 0 and blok != "layer1"; st = dict(color=RENK[1] if proj else IKINCIL, lw=1.4 if proj else 1, ls="--" if proj else "-"); c = y0 + .38
                kutu(p + .11, y0 + .14, .40, .48, "#dcebfb", RENK[0])
                ax.text(p + .31, c, "3×3\n3×3", ha="center", va="center", fontsize=6.5, linespacing=1.25)
                ax.plot([p + .02, p + .02, p + .60, p + .60], [c, y0 + .80, y0 + .80, c + .12], **st); ok((p + .60, c + .14), (p + .60, c), color=st["color"], lw=st["lw"], mutation_scale=6)
                ax.plot([p + .02, p + .11], [c, c], color=IKINCIL, lw=1); ax.plot([p + .51, p + .70], [c, c], color=IKINCIL, lw=1)
            ax.text(m, y0 + h + .07, ad, ha="center", va="bottom", fontsize=9, fontweight="semibold")
        else: ax.text(m, orta, ad, ha="center", va="center", fontsize=7.6, fontweight="semibold", linespacing=1.3)
        ax.text(m, y0 - .10, "×".join(map(str, cik[blok])), ha="center", va="top", fontsize=7.2)
    for a, ad in [(x[1], "7×7, adım 2"), (x[2], "3×3, adım 2")]: ax.text(a + .43, y0 + h + .08, ad, ha="center", va="bottom", fontsize=6.4, color=IKINCIL)
    # açıklama satırı
    y = 4.4
    ok((0, y), (.5, y)); ax.text(.58, y, "kısayol (kimlik) / veri akışı", va="center", fontsize=7.4)
    ok((3.2, y), (3.7, y), color=RENK[1], lw=1.4, ls="--"); ax.text(3.78, y, "1×1 projeksiyonlu kısayol (adım 2)", va="center", fontsize=7.4)
    for a, t in [(7.2, "eğitilir"), (8.5, "donuk")]: kutu(a, y - .09, .3, .18, BOYA[t][0]); ax.text(a + .38, y, t, va="center", fontsize=7.4)
    # deney bazında güncellenen bloklar
    for i, d in enumerate(ACIK):
        b = 1.98 - i * .47
        ax.text(-.12, b + .24, d, ha="right", va="center", fontsize=9, fontweight="semibold"); ax.text(-.12, b + .06, ALT[d], ha="right", va="center", fontsize=6.6, color=IKINCIL)
        for j, (_, k, _) in enumerate(SUTUN):
            if k is None: ax.text(x[j] + gen[j] / 2, b + .17, "–", ha="center", va="center", color=IKINCIL, fontsize=8); continue
            t = "eğitilir" if k in ACIK[d] else "donuk"; fc, tc = BOYA[t]; kutu(x[j], b, gen[j], .34, fc, fc); ax.text(x[j] + gen[j] / 2, b + .17, t, ha="center", va="center", fontsize=7.2, color=tc)
    ax.set_xlim(-1.25, son + .05); ax.set_ylim(.5, 4.55); kaydet(fig, "mimari_semasi.png")


if __name__ == "__main__": ciz()
