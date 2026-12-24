"""Rapor yorumları. Sayılar mümkün olduğunca sonuç nesnelerinden alınır."""
from decimal import Decimal, ROUND_HALF_UP
from rapor_ortak import tr
yp = lambda v, n=1: tr(100 * v, n)
yz = lambda v, n=0: "%" + tr(float(Decimal(str(round(100 * v, 6))).quantize(Decimal(1).scaleb(-n), ROUND_HALF_UP)), n)  # 57,5 -> 58


def OZET(oz, xa, mal, bo):
    f = lambda d: tr(oz[d]["makro_f1"]["ortalama"])
    return f"""<p>Sekiz kedi ve köpek ırkı 638 eğitim görüntüsüyle ayırt edildi. En yüksek test makro F1 değerini hiç eğitim yapılmadan kullanılan 1B verdi ({f('1B')}). Yalnız çıkış katmanı eğitilen 1C {f('1C')}, layer4 ince ayarı yapılan 1D {f('1D')}, sıfırdan eğitilen 1A ise {f('1A')} düzeyinde kaldı.</p>
<ul><li><b>Belirleyici etken ön eğitimdir.</b> 1C ile 1A arasındaki fark {yp(bo['1C-1A']['fark'])} yüzde puandır.</li>
<li><b>İnce ayarın ek getirisi gösterilemedi.</b> 1D − 1C farkı {tr(100*bo['1D-1C']['fark'],2,True)} yüzde puandır ve %95 aralığı sıfırı içerir.</li>
<li><b>Hazır ağırlıklı modeller hayvana bakıyor.</b> Yalnız arka plan bırakıldığında doğruluk 1B, 1C ve 1D'de {yz(xa['1B']['dogruluk_arka_plan'])}, {yz(xa['1C']['dogruluk_arka_plan'])} ve {yz(xa['1D']['dogruluk_arka_plan'])} düzeyine iner.</li>
<li><b>Güven ayrı bir sorundur.</b> 1C ve 1D doğru tahminlerinde bile düşük güvenlidir; en iyi kalibre model 1B'dir.</li></ul>"""


def EGITIM(k):
    v = {(x["deney"], x["tohum"]): x for x in k}; a = [v["1A", t]["val_f1"] for t in (42, 123, 2026)]
    return f"""<p>1A'da eğitim kaybı düzenli düşerken doğrulama F1 değeri epoch'tan epoch'a sert dalgalanır. Tohum 123, 3. epoch'taki değeri beş epoch geçemediği için 8. epoch'ta durdu. Doğrulama F1 değerinin {tr(min(a),2)}–{tr(max(a),2)} aralığına yayılması iki etkiyi birlikte taşır: başlangıç ağırlığı ve 160 görüntülük doğrulamayla çalışan erken durdurma. Bu protokolde 1A yakınsamış bir üst sınır değildir.</p>
<p>1C birkaç epoch'ta doygunluğa ulaşır. 1D'nin doğrulama F1 değeri 1C'yi kayda değer biçimde geçmez: tohum 42'de {tr(v['1C',42]['val_f1'],4)} → {tr(v['1D',42]['val_f1'],4)}, tohum 2026'da aynı kalır, tohum 123'te {tr(v['1C',123]['val_f1'],4)} → {tr(v['1D',123]['val_f1'],4)}. Eğitim F1 1,00'a yaklaştığı için ince ayara öğrenecek az hata kalmıştır. 1D'de başlangıçtaki 1C kaydı (epoch 0) en iyi kayıt karşılaştırmasına katılmadı; bu nedenle tohum 42'de, başlangıç değerinin ({tr(v['1D',42]['baslangic']['val_f1'],4)}) hafif altında kalan epoch {v['1D',42]['en_iyi_epoch']} ({tr(v['1D',42]['val_f1'],4)}) seçildi.</p>"""


def TEST(oz, bo, mm, ortm):
    return f"""<p><b>Karşılaştırma.</b> 1B ile 1D arasındaki {tr(100*abs(bo['1D-1B']['fark']),2)} yüzde puanlık farkın aralığı sıfırı çok az içerir; 1B'nin üstünlüğü kesin değildir. 1B 799 görüntüde yalnız 7 hata yapar. Bunun makul açıklaması, sekiz sınıfın da ImageNet'te bulunması ve çıkış katmanının orada binlerce örnekle eğitilmiş olmasıdır. 1C aynı özelliklerden bu katmanı 638 örnekle yeniden öğrenir.</p>
<p><b>Kalibrasyon.</b> 1C ve 1D'nin ECE değeri 1B'den yüksektir ({tr(oz['1C']['ece']['ortalama'])} ve {tr(oz['1D']['ece']['ortalama'])}; 1B {tr(oz['1B']['ece']['ortalama'])}). Güvenilirlik eğrisi köşegenin üstündedir: modeller aşırı güvenli değil, gereğinden az güvenlidir. En çok bozulan koşu, 2. epoch'ta seçilen 1C tohum 123'tür (ECE {tr(mm['1C',123]['ece'])}). F1 ile erken durdurma, sıralama doğru olduğu anda durduğu için olasılıkların keskinleşmesini beklemez. 1A'da ise hatalar çok olduğu hâlde güven yüksektir.</p>"""


def TEMSIL(t):
    return f"""<p>1B ve 1C özelliklerinin en büyük mutlak farkı {tr(t['1B_1C_en_buyuk_mutlak_fark'],1)}'dır. Gövde, BatchNorm istatistikleri ve dönüşümler birebir aynıdır; iki deneyin tek farkı çıkış katmanıdır.</p>
<p>1A'da siluet negatiftir ({tr(t['1A']['siluet'])}) ve ilk iki bileşen varyansın %{tr(100*sum(t['1A']['pca_varyans']),0)}'ini taşır. Temsil az sayıda yöne çökmüştür ve bu yönler ırkları ayırmaz. 1B/1C'de siluet {tr(t['1B']['siluet'])}'e çıkar.</p>
<p>1D'de siluet {tr(t['1D']['siluet'])}'a <b>düşer</b>. Sınıflar arası uzaklık {tr(t['1B']['siniflar_arasi'],2)}'den {tr(t['1D']['siniflar_arasi'],2)}'e çıkmış, ancak sınıf içi uzaklık daha çok artmıştır ({tr(t['1B']['sinif_ici'],2)} → {tr(t['1D']['sinif_ici'],2)}). İnce ayar bu veri miktarında sınıfları sıkılaştırmamıştır. Test F1'in değişmemesiyle uyumludur. Ön eğitimli modellerde en yakın iki merkez Samoyed ve Great Pyrenees'tir; bu, eğitim öncesi karışma hipotezini temsil düzeyinde destekler.</p>"""


def XAI(x):
    return f"""<p><b>Odak.</b> Odak farkı 1A'da {tr(x['1A']['odak_farki'],3,True)}, 1D'de {tr(x['1D']['odak_farki'],3,True)}'tir. Ön eğitimli üç modelde 80 görüntünün tamamında pozitiftir. 1A bazı örneklerde çimen veya boş duvara odaklanır (Şekil 11, Samoyed ve Beagle sütunları).</p>
<p><b>Müdahale kontrolü.</b> Haritanın en etkin %15'i kapatılınca gerçek sınıf olasılığı 1D'de {tr(x['1D']['dusus_ust15'],2)} düşer. Aynı şekil ve büyüklükteki rastgele bölgede düşüş {tr(x['1D']['dusus_rastgele'],2)}'dir. Haritalar modelin gerçekten kullandığı alanı gösterir. 1B'deki daha küçük düşüş ({tr(x['1B']['dusus_ust15'],2)}), kararın görüntüye daha dağıtık kanıtla dayandığını düşündürür.</p>
<p><b>Nesne ve arka plan.</b> Arka plan silindiğinde 1B ve 1C'nin doğruluğu %99, 1D'ninki %98'dir. Hayvan silindiğinde doğruluk şans düzeyinin (%12,5) biraz üstüne iner. Fark, arka plandaki küçük ipuçlarından ya da hayvan siluetinin doldurulmuş biçiminden gelebilir; bu deney ikisini ayıramaz. 1A arka plan silinince de kayba uğrar ({yz(x['1A']['dogruluk'])} → {yz(x['1A']['dogruluk_hayvan'])}), yani bağlama daha bağımlıdır. Tek renkli dolgu, modellerin eğitimde görmediği bir girdidir; düşüşlerin bir bölümü bundan kaynaklanabilir.</p>"""


KATMAN = """<p>layer1 (56 × 56) kenar, tüy dokusu ve parlaklık geçişlerini piksel düzeyinde korur. layer2'de (28 × 28) yanıtlar seyrekleşir. layer4'te (7 × 7) her hücre geniş bir alanı özetler; hayvanın hatları seçilemez, yalnız kabaca nerede etkin olduğu görülür. Grad-CAM haritalarının yumuşak ve kaba görünmesinin nedeni bu 7 × 7 çözünürlüktür. İlk dört kanal keyfî bir örneklemdir; kanallara tek tek anlam yüklenmemiştir.</p>"""


def BOZULMA(b):
    v = lambda d, a, s: tr(b[(b.deney == d) & (b.aile == a) & (b.duzey == s)].dusus_yp.iloc[0], 1)
    return f"""<p>Parlaklık, kontrast ve döndürme ön eğitimli modelleri en çok birkaç görüntü düzeyinde etkiler. Asıl kırılganlık %20 kapanmadır: 1B {v('1B','Kapanma','%20')}, 1C {v('1C','Kapanma','%20')}, 1D {v('1D','Kapanma','%20')} yüzde puan kaybeder. Güçlü bulanıklıkta da 1C ve 1D ({v('1C','Bulanıklık','7×7, σ=1.6')} ve {v('1D','Bulanıklık','7×7, σ=1.6')}), 1B'den ({v('1B','Bulanıklık','7×7, σ=1.6')}) çok kaybeder. İnce ayarın dayanıklılığı artırdığına dair bir kanıt yoktur.</p><p>1A'nın bazı düşüşleri küçük veya negatiftir. Bunun nedeni dayanıklılık değil, temiz başarının zaten düşük olmasıdır. n=80'de 1–4 yüzde puanlık farklar bir-üç görüntüye karşılık gelir ve sıralama için kullanılmamalıdır.</p>"""


def TARTISMA(oz, mal, mm, ortm, xa):
    return f"""<p><b>En sık karışan ırklar.</b> Karışma hipotezi kısmen doğrulandı. Great Pyrenees → Samoyed, 1A tohum 42 ve 2026'da en sık hatalar arasındadır, 1C tohum 123'te ise en sık hatadır (6 görüntü). Ortanca 1D koşusunda en sık karışan iki ırk Siamese ve chihuahua'dır (4 görüntü). İkisi de kısa tüylü, dik kulaklı ve krem renklidir; ön plan renkleri tek başına bu hatayı öngörmez.</p>
<p><b>Doğru ve yanlış örnekler.</b> 1D, önceden seçilen 80 örnekte hata yapmadığı için yanlışlar aynı kuralla tüm testten alındı. Bu değişiklik <code>degisiklik_gunlugu.md</code> dosyasındadır.</p>
<ul><li><i>Doğru, chihuahua_64 ve pug_82:</i> güven 0,99'un üzerindedir. Tek 28 × 28 pencereyi kapatmak olasılığı en çok 0,02 düşürür; kanıt birden çok bölgeye yayılmıştır. pug_31'de göz bölgesi 0,10 düşüş yaratır.</li>
<li><i>Yanlış, Siamese_224 → chihuahua (0,84):</i> harita hayvanın üzerindedir ama gövde kıvrılmış ve yüz küçüktür. Kanepe dokusunu veya gövdeyi kapatmak doğru sınıfın olasılığını 0,12'ye kadar <b>artırır</b>. Bu bölgeler yanlış karara katkı vermiştir.</li>
<li><i>Yanlış, pomeranian_35 → Persian (0,81):</i> açık renkli, kabarık tüylü ve basık yüzlü görünen bir örnektir. Tahmin edilen sınıfın haritası yüz ve tüy kütlesini kapsar. Model hayvana bakmış, ırk ipucunu yanlış yorumlamıştır.</li>
<li><i>Yanlış, chihuahua_196 → pomeranian (0,74):</i> uzun tüylü bir Chihuahua'dır. Aynı görüntüyü 1B de yanlış sınıflandırır.</li></ul>
<p>Üç yanlışta da odak farkı pozitiftir. Yani "hayvana odaklanma" doğru karar için gerekli görünse de yeterli değildir; ısı haritası tek başına hatayı ele vermez.</p>
<p><b>İnce ayar savunulabilir mi?</b> 1D'nin ek eğitimi {tr(mal.egitim_dk['1D']*60,1)} saniye, 1C dahil toplamı {tr(mal.egitim_dk_1C_dahil['1D']*60,1)} saniyedir. Çıkarım maliyeti aynıdır. Maliyet düşük olsa da F1, siluet ve bozulma sonuçlarında ölçülebilir bir kazanç yoktur. Bu nedenle bu görevde önerilen model 1B'dir. Hedef sınıflar ImageNet'te bulunmasaydı 1B kullanılamazdı; o durumda 1C ilk tercih, 1D ise daha çok veriyle denenecek seçenek olurdu.</p>"""


SINIR = """<ul><li>Üç tohum, başlangıç belirsizliğini kabaca ölçer. Bölünme tek olduğu için veri seçiminin etkisi ölçülmedi.</li><li>Doğrulama 160 görüntüdür; bir görüntü makro F1'i yaklaşık 0,6 yüzde puan değiştirir. 1C ve 1D seçimi bu gürültüden etkilenir.</li><li>1B, hedef sınıflarla ön eğitim sınıflarının çakışmasından yararlanır. ImageNet ile Pet arasında aynı fotoğrafın bulunma ihtimali denetlenmedi.</li><li>XAI ve bozulma analizleri 80 görüntü ve ortanca tohumla sınırlıdır.</li><li>Merkez kırpma ön planın bir bölümünü keser; bu durum bütün modelleri aynı biçimde etkiler.</li></ul>"""
TEKRAR = "<code>test</code> aşaması kayıtlı ağırlıklarla ikinci kez çalıştırıldı: 7.990 tahminin tamamı ve olasılıkları birebir aynı çıktı. Aynı donanımda tohumlar ve deterministik işlemler sabittir; farklı GPU veya sürümde küçük farklar beklenir."
