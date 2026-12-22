# EffiTrack teknik revizyon paketi

Başlangıç ff254c5. Çalışma dalı research/hrss-checklist. [39 görev](checklist.md) içinde 34 teknik çıktı tamamlandı, 5 madde kısmi. P0 için 14/15. Özgün Word dosyası, gönderilen PDF, eski veri ve skorlar değişmedi. [PDF düzeltmeleri](paper_notes.md) ve [İngilizce yöntem notu](methods.md) makale yazarına aktarılabilir.

## Öncelikli bulgular

1. [Tablo 3 dosya sayıları](audit/table3.csv) gönderilen PDF ile eşleşti. Bu tam dosyaların hiçbirini yeni deneylerde dengeleme girdisi olarak kullanmadık. Ham anomalous kayıtlarını çevrimlere ayırdıktan sonra yalnız eğitim verisini dönüştürdük. Eski dengeleme notu gerçek alt örnekleme sayılarıyla çelişiyor.
2. [Ayrım testi](audit/isolation.csv) eski rastgele RF kıyasında eğitim ve sınama arasında standartta 98–104, optimize modda 109–111 ortak pozitif aralık buldu. Çevrim ayrımında eğitim, doğrulama ve sınama arasında ortak çevrim, ortak pozitif aralık ve eğitimden sınamaya özdeş tam sensör vektörü sıfır. Aynı gerçek arızanın birden fazla çevrime yayıldığına dair harici kimlik kaydı bulunmuyor.
3. [P0 skoru](audit/p0.csv) temel RF ortalama F1 değerinin standartta %93,17’den %42,33’e ve optimized modda %93,05’ten %41,21’e indiğini gösteriyor. LSTM’nin 16 adımı tek tek doğrulandı. Ortalama F1 %43,32 ve %35,61. Bunlar temel model kıyaslarıdır. Önceki çok aşamalı sistemlerin birleştirilmiş F1 oranlarıyla doğrudan sıralamayın.
4. Etiket kaynağına ilişkin açık nokta için veri sağlayıcısından olay kimliği, enjeksiyon kuralı veya saha arızası kaydı, şiddet ve doğrulayan kişi/ekip talep edilmeli. [221 pozitif aralık](audit/intervals.csv) süreleri son ve ilk zaman damgası farkıdır. Fiziksel arıza sayısı değildir.

## Kıyas kapsamı

[Ortak tablo](tables/comparison.csv) iki modda 26 yapılandırma × 5 kat, [ham sonuçlar](tables/all_folds.csv) 260 kayıt. AP ve trapez AUPRC farklı hesaplar. Her katın doğrulama eşiği ayrıdır. 19 yapılandırmada 190 yeni değerlendirme doğrulandı. [Arşiv kıyası](verified/replay.csv) 130 eşdeğer değerlendirmede en büyük mutlak skor farkının 5 × 10⁻¹⁴ altında olduğunu gösterir. Ayrıca revision/verify.py eski 190 sonucu doğruladı. Üst üste kullanılan veri yeni bir bağımsız test sayılmaz.

Kalan yedi aile gerçek 16×18 geçmişte CNN, RNN, GRU, CNN–LSTM, encoder, encoder–decoder ve TFT tarzı değişken ağırlığı, LSTM ve dikkat katmanlarından oluşan sadeleştirilmiş bir modelle karşılaştırıldı. Bunlar PyTorch uyarlamalarıdır. TFT_style tam TFT değildir. Özgün ağların birebir yeniden üretildiği iddia edilmemeli. Eğitim zamanı veri hazırlamayı, test zamanı test girdisinin dönüşümünü ve puanlamayı içerir. Eşik seçimi süreye dahil değildir. İlk 19 kol sırayla, son yedi kol beş kat eşzamanlı çalıştı. Süreler yön gösterir, donanım hız sıralaması değildir.

## Yerel yük deneyi

Intel Core Ultra 7 255HX, 20 fiziksel ve 20 mantıksal çekirdek, 33.752.997.888 bayt RAM, Windows 11 x64. Python 3.12.14, Java 17.0.12, Kafka 3.9.1 tek yerel KRaft broker ve denetleyici, konu başına bir bölüm, 127.0.0.1, Spark Core 3.5.5 local[2], tek JVM içinde iki görev yuvası, iki RDD bölümü. Sürücü üst sınırı 2 GiB, broker 768 MiB. Ağ dışarı açılmadı. Arşiv projesi Scala 2.11.8, Spark Streaming 2.3.1, Kafka istemci 2.0.0, varsayılan local[*] ve 10 saniye. Eski broker sürümü ve çalıştırma makinesi doğrulanmadı.

Yeni deneyde standard kat 0 eğitiminde 100 ağaçlı RF eğitildi. Test kayıtlarının 18 özelliği döngüsel beslendi. Etiketler puanlamaya girmedi. Python tek süreçte, JVM Kafka üreticisi ve tüketicisi üzerinden aynı ağacı Spark Core ile çalıştırdı. Her partiden önce 100 ms bekleme, en fazla 1000 kayıt. Kafka tüketicisi ayrıca 100 ms’ye kadar bekleyebilir. 2 saniye ısınma sonrası her hızda bir kez 5 saniye trafik verildi. Her yolda 13.000 ölçüm ve 200 ısınma kaydının sıra ve skor eşitliği denetlendi. Gecikme planlı varıştan skorun hazır olmasına kadar, hız son skor süresine kadar ölçülür. Çıkış konusuna yazma dahil değildir.

| Hedef / sn | Python / sn | Kafka–Spark / sn | Python p95 ms | Kafka–Spark p95 ms | En yüksek poll sonrası lag |
|---:|---:|---:|---:|---:|---:|
| 100 | 98,50 | 87,60 | 101,41 | 252,02 | 15 |
| 500 | 497,44 | 440,83 | 103,70 | 237,32 | 65 |
| 2000 | 1972,60 | 1747,23 | 110,00 | 239,80 | 257 |

[Ölçümler](probe4/summary.csv) üretici, tüketici ve Spark JVM sürecinin CPU saniyesini ve örneklenen heap belleğini kapsar. Broker hariçtir. Python için yalnız süreç CPU ölçülmüştür. Lag son ofset eksi tüketici konumudur, partide işlenmekte olanları içermez. Her hızda yeni konu açıldığı için başlatma maliyeti vardır. Bu kısa koşularda Python daha hızlıydı. Kıyas özgün Scala hattının birebir tekrarı, uzun dönem kapasite veya çok düğümlü ölçeklenme testi değildir.

## Tekrar çalıştırma

Proje kökünden .venv-review veya [sabit paketler](requirements.txt) ile çalıştırın. Üreticiler dolu klasörlere yazmayı reddeder. Yeni bir çalışma kopyasında daha önce oluşturulan çıktı klasörlerini kopyalamadan, kaynak kodu ve bağımlı eski revision/results verilerini kullanın. Salt okuma denetimleri ilk iki satırdır.

```powershell
python -m unittest discover -s revision -p test_revision.py
python revision/verify.py revision/results
python revision/checklist/audit.py
python revision/checklist/benchmark.py
python revision/checklist/validate.py
python revision/checklist/networks.py
python revision/checklist/deliver.py
python revision/checklist/figures.py
mvn -f revision/checklist/pom.xml dependency:copy-dependencies
python revision/checklist/load_test.py revision/checklist/target/dependency probe4
```

JDK 17 için JAVA_HOME gerekir. Yeni ölçüm üç farklı hızda aynı modeli karşılaştırır. Geçici broker testin sonunda kapatılır. Ana proje, kod, arşiv ispatları ve veri dosyaları olmadan yalnız teslim arşivi tüm deneyleri yeniden çalıştırmaya yetmez.
