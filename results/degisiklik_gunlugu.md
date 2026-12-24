# Test sonrası değişiklik günlüğü (Soru 1)
Model, ayar, eşik, ağırlık ve ana tahminler testten sonra değişmedi (`tahminler_test.csv` ilk ve tek ana çalıştırmadır).

- 2026-12-24: Hata örnekleri önce 80'lik alt kümeden seçilecekti. 1D bu alt kümede hiç hata yapmadı. Yönerge en az iki yanlış örnek istediği için
  yanlışlar tüm testten (799) aynı kuralla (en yüksek güvenli üç) alındı ve `hata` aşamasına ayrıldı. Bu yalnız nitel örnek seçimini etkiler;
  hiçbir metriği değiştirmez. Bu nedenle `test_plani.json` içindeki `main_sha256`, teslim edilen `main.py` özetinden farklıdır.
- 2026-12-24 (son rapor turu): Hiçbir model, ağırlık ve ana test metriği değiştirilmemiştir; hiçbir deney aşaması yeniden çalıştırılmamıştır.
  - Rapor: ResNet-18 blok şeması eklendi (`mimari_sema.py`, `figures/mimari_semasi.png`, Şekil 5); sonraki şekiller bir numara kaydı.
  - Rapor: kaynak ve katkı beyanı yazıldı; bu paketle ilgisiz bir plan cümlesi kaldırıldı; gri ton formülü ve kırpma kaybının yaklaşık hesaplandığı belirtildi.
  - Rapor: 1D'de epoch 0'ın en iyi kayıt seçimine katılmadığı açıklandı. "1D, 1C'yi geçmez" ifadesi "kayda değer biçimde geçmez" oldu (tohum 123'te 0,9750 → 0,9751).
  - Rapor: 1A nesne kontrolündeki yuvarlama düzeltildi (%57 → %58, tablodaki 0,575 ile uyumlu); iki örnek kimliği dosya adlarıyla aynı yazıldı.
  - `main.py`: `cam_tanimli` artık yalnız geçerli piksellere bakar; `xai_olcumleri.csv` yazımında 1B tohumu "deterministik" olur; `kilit()` açıklaması güncellendi. Mevcut CSV'de yalnız 1B satırlarının boş `tohum` alanı dolduruldu, sayısal sütunlar aynıdır.
  - `README.md`: CUDA sürümü, teslim boyutu ve yeni dosyalar eklendi.
