# EffiTrack | Hakem revizyonu ve deney raporu

**Karar.** Rastgele satır başarısını yeni çevrimlerde beklenen performans olarak vermeyin. İki modda da RF test satırlarının yaklaşık %87'sinin 18 sensör değeri eğitimde aynen var. Çevrimleri ayırınca bu oran sıfır. Aynı anda hem örnek bağımlılığı hem de dağılım değişebildiği için farkın tamamını kopyalara yükleyemeyiz. Mevcut yanlış alarm oranları otomatik saha kullanımı için güçlü bir gerekçe sağlamıyor.

[İş planı](PLAN.md) · [İngilizce yanıt taslağı](RESPONSE.md) · [Özet](results/summary.csv) · [190 değerlendirme](results/metrics.csv) · [Etiket aralıkları](results/segments.csv) · [Vektörel şekil](results/comparison.pdf)

![RF ayrım duyarlılığı ve görülmemiş çevrimlerde AP](results/comparison.png)

Noktalar eşit ağırlıklı kat ortalaması, çizgiler ±1 örnek standart sapmasıdır. Mod aktarımı tek ayrımdır. Renk ve simge eğitim modunu gösterir. Paneller farklı ölçüt ve ölçek kullanır.

## Bayraktar ile örtüşme ve savunulabilir katkı

[Bayraktar ve Gökçen, 2020, s. 92–94 ve 103 vd.](https://dergipark.org.tr/tr/download/article-file/1273723) ile her iki modda toplam, normal ve pozitif sayıları tam eşleşiyor. Dosyaların bayt düzeyinde aynı olduğu doğrulanmadı. [inIT veri kartı](https://www.kaggle.com/datasets/init-owl/high-storage-system-data-for-energy-optimization) Lemgo demonstratöründeki dört bant, iki ray, tek paket ve iki hareket düzenini açıklıyor. Bant ölçüleri 64 × 8,5 × 29,7 cm. BHL/BHR hareketli, BLO/BRU sabit, HR/HL ray. Kodların açılımı ayrıca teyit edilmeli. [HRSS üzerine diğer çalışma](https://doi.org/10.1088/3049-4761/aeae31) Weg ile ilişkili ölçümü mesafe olarak tanımlıyor ve XGBoost ile OCSVM de içeriyor. Akım varsayımıyla P=VI denetimi kurmayın.

| Boyut | Bayraktar ve Gökçen | Bu revizyon |
|---|---|---|
| Veri | İki modu ayrı değerlendiriyor | Aynı sayılara sahip etiketli dosyalar, 18 girdi, zaman yalnız sınır bulmada |
| Ayrım | Matrisler toplam sınıf sayılarını kapsıyor. Çevrimlerin ayrıldığına dair açık tarif saptanmadı. Rastgele ayrım kullandıklarını varsaymıyoruz | Aynı RF ile satır, ayrık çevrim ve iki yönlü mod aktarımı |
| Yöntem | NB, LR, YSA, C4.5, RF, kNN dahil sınıflandırma | Güçlendirilmiş ağaçlar, normal örnekle eğitilen dört yöntem, gerçek geçmiş penceresi ve örnekleme kontrolleri |
| Sonuç | RF doğruluğu yaklaşık %98 | Yeni çevrimlerde sıralama, eşik, yanlış alarm ve operasyon yükü farklı sorular. Önceki doğrulukla F1 doğrudan karşılaştırılmaz |

Katkı önerisi, aynı sensör durumlarının tekrarının değerlendirmeye etkisini ölçmek ve zaman bilgisinin yeni çevrimlere ve modlara ne ölçüde taşındığını sınamaktır. Eski depoda da mod aktarımı vardı. İlk kez mod aktarımı veya yeni algoritma iddia etmeyin.

## Verinin sınırları

| Mod | Satır | Pozitif | Oran | Zaman sıfırlamasından türetilen grup | Pozitif aralık | Medyan zaman farkı |
|---|---:|---:|---:|---:|---:|---:|
| Standart | 23.645 | 5.670 | %23,98 | 106 | 106 | 1,463 |
| Optimize | 19.634 | 4.517 | %23,01 | 111 | 115 | 1,145 |

Yalnız HRSS_anomalous dosyalarındaki Labels kullanıldı. HRSS_normal dosyaları ayrı ve tamamen sıfır etiketli (25.907 ve 21.329). Bunların eğitimdeki pozitiflerle aynı fiziksel çalışmalardan türetilip türetilmediği bilinmiyor. %23, seçilmiş dosyadaki pozitif satır payıdır. Aralık aynı grup içinde kesintisiz 1 dizisidir. Süre son eksi ilk Timestamp değeridir, örnek aralığı eklenmedi. Birim, bağımsız arıza sayısı, türü, şiddeti, enjeksiyon ve onaylayan kişi için üretici kaydı gerekir.

Bayraktar s. 94'te %60 eşik bildiriyor. Yerel AnomalyDetection.scala normal dosyaları okuyup başka adla yazıyor. Uygulanan fonksiyonun mutlak değeri en fazla 1/(√3 × π^0,25) ≈ 0,434 olduğundan 0,6 koşulu sağlanamaz. Bu kod mevcut etiketlerin kaynağı olarak gösterilemez. Ham anomalous dosyalarında kesirli ölçüm taşıyan satırların standartta 1.233/1.288'i, optimized modda 1.259/1.329'u pozitif. Girdileri yuvarlayınca RF AP 0,355 ve 0,360 oldu. Bu kontrol etiket mekanizmasını kanıtlamaz.

## Protokol ve sonuçlar

Tohum 42. Dosya sırası korunur. Zaman geriye gittiğinde yeni grup açılır ve başlangıcın sıfır olduğu sınanır. Beş karıştırılmış GroupKFold parçasının biri test, sıradaki doğrulama, üçü eğitimdir. Bu bir ileri tarih tahmini değildir. Tanı için aynı oranlarda StratifiedKFold kullanıldı. Aktarımda kaynak kat 1 doğrulama, kalan dört kat eğitim, diğer dosyanın tamamı testtir. Hedefle eşik seçilmez. Tüm yöntemlerde doğrulama F1'ini en yüksek yapan eşik kullanılır. Normal sınıfla eğitilen yöntemler de bu aşamada etiket kullanır. AP, sklearn average precision değeridir. Kat sapması güven aralığı değildir.

| RF ayrımı | Standart kaynak F1 | Optimize kaynak F1 | Standart AP | Optimize AP |
|---|---:|---:|---:|---:|
| Rastgele satır | 0,932 | 0,931 | 0,966 | 0,960 |
| Ayrık grup | 0,423 | 0,412 | 0,360 | 0,360 |
| Diğer mod | 0,294 | 0,384 | 0,209 | 0,282 |

- RF_delta güncel 18 değere 1, 4 ve 15 satır önceki değerlere göre farkları ekler. Grup AP değerleri 0,410 ve 0,421 ile incelenenler içinde en yüksek. F1 0,461 ve 0,407. Normal satırlarda yanlış alarm %45,6 ve %46,3. Optimize kaynaktan standarda aktarımda yanlış alarm yaklaşık %99,99. Eşik taşınabilirliği zayıf. Bu sonradan eklenen keşifsel karşılaştırma için bağımsız tekrar gerekli.
- RF, XGBoost, LightGBM ve CatBoost için 100 ağaç/iterasyon kullanıldı. IF, OCSVM, novelty LOF ve 18–16–4–16–18 otoenkoder yalnız normal eğitim satırlarına uyarlandı. İlk 250 iterasyonlu otoenkoder bazı katlarda yakınsamadı. Sonuçlarda tüm katlar için üst sınırı 1.000 olan erken durdurmalı tekrar kullanıldı.
- Eski formal_runtime_config.json ve runner.py tek satırı 6×3 sensör grubuna çeviriyor. Yeni LSTM 16×18, mevcut ve önceki 15 ölçümü kullanır. Başlangıçta ilk gözlem sola tekrarlanır. Eğitimde ölçekleme, 32 gizli birim, Adam, 15 epoch. Grup AP 0,380 ve 0,319. Gerçek geçmiş her modda üstünlük sağlamadı.
- RF ile yalnız eğitimde alt örnekleme, sınıf ağırlığı, ham uzayda beş komşulu SMOTE ve pozitif aralıkları tekrar çekme karşılaştırıldı. Son blok denge için kesilebilir. RF blok sırasını modellemez. SMOTE AP 0,327 ve 0,324, blok AP 0,350 ve 0,341. SMOTE çiftlerinin %41,0 ve %39,9'u farklı pozitif aralıklardan. Altı güç kanalının sıfır dışı olma deseninde eğitimde görülmeyen oran %0 ve %0,021. Bu kaba kontrol fiziksel geçerliliği kanıtlamaz. Faz ve toleranslar alınana kadar ana tabloda ham eğitim önerilir.
- Aralık isabeti en az bir pozitif tahmin demek. RF 105/106 ve 110/115 aralığa isabet ederken normal satırların %55,7 ve %53,7'sini yanlış işaretledi. Tek başına aralık isabeti yanıltır.

## Eski tablolar ve işletim

Tablo 3 için hazır dengeli CSV'ler gerçekten var. Standart SMOTE sınıf başına 17.975, alt örnekleme 5.670. Optimize için 15.117 ve 4.517. balance data count.txt alt örnekleme ile uyuşmuyor. effitrack_eval/data.py bütün diziyi dengeleyebiliyor, runner.py verilen diziyi katlara ayırıyor. run_generalization_suite.py içinde eğitim tarafında dengeleme de var. Hangi eski tabloyu hangi koşunun ürettiği kesinleşmeden sızıntısızlık sözü vermeyin. Yeni deney bu CSV'leri kullanmaz.

build_anomaly_value_report.py pozitif sayısını ortalama kesinlik ve duyarlılıktan tahmin ediyor. build_bv_test_plan.py %76,56 değerini sabit kaydediyor. Bu ikili tahmin senaryosu %23,44 inceleme ima eder. Orijinal tablo hesabının satır izi eksik. KafkaConsumerRF.scala eşikleriyle skor ≤0,2 normal, >0,8 alarm, arası (0,2, 0,8] inceleme. Yalnız belirsizler incelenirse aşağıdaki sayımlar geçerli.

| Kaynak | İnceleme / toplam | Yük | Azalma |
|---|---:|---:|---:|
| Kayıtlı RF ile yeniden puanlama, bv_bigdata_suite_results.json | 42.854 / 49.552 | %86,48 | %13,52 |
| Arşiv canlı günlüğü, 51 parti | 27.986 / 31.479 | %88,90 | %11,10 |

Aynı evren veya canlı ölçüm gibi birleştirmeyin. Yeniden puanlamada 53 alarm, 6.645 normal var. Spark 2.3.1, local[*] ve 10 s parti bilgisi arşivde bulunuyor. Eski CPU, RAM, ağ ve özgün makale kaynakları eksik. Yeni Spark/Kafka yük deneyi yapılmadı. Ölçek gereksinimi sonuç olarak sunulmamalı.

## Tekrar ve denetim

Depo kökünde Python 3.12.14 ve ayrı sanal ortam kullanıldı. Yeni sonuç dizini mevcutsa deney durur. NPZ dosyalarındaki sıfır tabanlı train, val, test indisleri kaynak CSV veri satırlarına karşılık gelir. Aktarımda test karşı moda aittir. Her model dizisinde önce doğrulama sonra test skorları vardır. Sıkıştırılmış dosyalarda ham sensörler yoktur.

~~~powershell
python -m pip install -r revision/requirements.txt
python revision/test_revision.py
python revision/audit.py
python revision/verify.py revision/results
python revision/experiment.py revision/repeat01
python revision/verify.py revision/repeat01
python revision/figure.py revision/repeat01
~~~

verify.py kaynak özeti, ayrım, test kapsamı, skorlar, eşikler, karışıklık matrisi ve özet tutarlılığını kontrol eder. 150 grup, 30 aktarım ve 10 satır değerlendirmesi vardır. Tek tohum, türetilmiş grup kimlikleri ve aynı veri üzerinde keşifsel model karşılaştırması kısıttır. Yeni bağımsız makine veya saha doğrulaması yoktur.
