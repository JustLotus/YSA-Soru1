# Soru 1: CNN, Transfer Öğrenme, İnce Ayar ve XAI
JustLotus

## Çalıştırma
Python 3.12 ve CUDA destekli bir GPU önerilir.

```
pip install -r requirements.txt
python main.py                  # bütün aşamalar; biten eğitimler atlanır
python main.py --asama test     # tek aşama
```
`requirements.txt` CUDA 13.2 sürümüne (`cu132`) sabittir; farklı bir CUDA sürümünde veya CPU'da ortama uygun PyTorch ve TorchVision wheel'leri kurulmalıdır.

Aşama sırası: `veri, eda, egit, dondur, test, temsil, xai, hata, bozulma, maliyet, rapor`.

Veri otomatik olarak `data/` klasörüne iner (yaklaşık 811 MB). Başka bir konum için `YSA_VERI` ortam değişkenini ayarlayın.
Rapor PDF'i Edge veya Chrome ile üretilir.

Sıfırdan eğitmek için `models/`, `results/egitim/` ve `results/test_plani.json` silinmelidir. Teslim edilen ağırlıklarla
`python main.py --asama veri test` çalıştırılırsa yeni tahminler `results/tahminler_test_tekrar.csv` dosyasına yazılır ve ilk tahminler korunur.

## Veri ve ağırlıklar
- Oxford-IIIT Pet: https://www.robots.ox.ac.uk/~vgg/data/pets/ (arşiv SHA-256 değerleri `results/veri_kaydi.json` içinde)
- ResNet-18 `IMAGENET1K_V1`: TorchVision otomatik indirir.

## Donanım, süre, tohumlar
RTX 5060 Ti 16 GB, Ryzen 7 7800X3D, 16 GB RAM. Eğitimlerin toplamı yaklaşık 2,5 dakikadır. Tohumlar 42, 123, 2026. Tam sürümler `results/ortam.json` içindedir.

## Dosyalar
| Yol | İçerik |
|---|---|
| `config.json` | Bütün deney ayarları |
| `main.py`, `pet_veri.py`, `ortak.py` | Ana kod, veri hazırlama, yardımcılar |
| `rapor.py`, `rapor_ortak.py`, `yorum.py`, `mimari_sema.py` | Rapor üretimi ve mimari şeması |
| `figures/` | Rapordaki bütün şekiller; `mimari_semasi.png` ResNet-18 blok şemasıdır |
| `results/split.csv`, `kopya_adaylari.csv`, `test_plani.json` | Bölünme, kopya denetimi, testten önce sabitlenen plan |
| `results/tahminler_test.csv` | Kimlik, deney, tohum, gerçek sınıf, sekiz olasılık |
| `results/test_metrikleri.json`, `test_ozet.json`, `onyukleme.json` | Koşu bazında ve özet ölçütler |
| `results/ozellik512_*.npz`, `temsil.json` | 512 boyutlu temsiller ve ölçümleri |
| `results/xai_*`, `hata_ornekleri.json` | Grad-CAM, kapatma, nesne/arka plan ölçümleri |
| `results/bozulma*.csv/json` | Bozulma sonuçları, tahminleri, parametreleri |
| `results/degisiklik_gunlugu.md` | Testten sonra yapılan değişiklikler |
| `models/` | Bütün koşuların en iyi ağırlıkları |

## Teslim boyutu
Zip dosyası `models/*.pt` nedeniyle yaklaşık 448 MB'tır. Yükleme sistemi sınırı daha düşükse ağırlıklar özel bir bağlantı üzerinden sunulabilir.
