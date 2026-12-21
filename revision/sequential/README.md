# Olasılıksal gerilim ve ardışık alarm deneyleri

53c8497 üzerinden [bb692ce planı](protocol.md) ile 25 kural puanlama öncesinde sabitlendi. Üç hedefi birlikte geçen kural bulunmadı. Son blok doğrulamasından seçilen check, optimize fresh2'de 34/3066 ile %1 sınırını aştı. Önceden tanımlanan ikincil high, iki yanlış alarm kontrolünü de geçen seçenekler arasında en yüksek gerilim recall değerine ulaştı. Canlı sistem değişmedi.

| Kural | İlk çekiliş | İkinci çekiliş | Maksimum etiketli FPR | Maksimum temiz FPR | Etiketli ihlal |
|---|---:|---:|---:|---:|---:|
| strictest | %52,07 | %53,97 | %0,978 | %0,662 | 0/46 |
| high | %53,22 | %55,36 | %0,978 | %0,662 | 0/46 |
| check | %55,26 | %56,64 | %1,109 | %0,662 | 1/46 |
| cusum | %55,97 | %57,44 | %3,637 | %3,657 | 17/46 |
| sprt | %54,41 | %56,00 | %1,545 | %1,345 | 5/46 |
| interval | %82,15 | %81,49 | %20,130 | %21,845 | 46/46 |

[İlk](results/old/comparison.csv) ve [ikinci](results/new/comparison.csv) çekilişte aynı kronolojik son blokta 540'ar sentetik müdahale var. Payda, gerilimin gerçekten değiştiği ve ilgili sürücü gücünün en az 1000 olduğu satırlardır. Alarm sistem genelinde değerlendirilir. Eşlenmiş temiz kontrol ve etiketli normal satırlar ayrı FPR paydalarıdır. Katlar örtüşür. Önceki çalışmalar aynı grupları ve çekilişleri incelediği için sonuçlar keşifsel. Bağımsız saha doğrulaması yapılmadı.

## 1. Gerilim dağılımı

BLO ve BHL için güç, hareket ve geçmiş güncellemelerle ürün tahmini düzeltmesinin %10, %50 ve %90 koşullu yüzdelikleri ayrı LightGBM modelleriyle öğrenildi. Anlık gerilim model girdilerine eklenmedi. Yenileme zamanları diğer deneylerdeki gibi sensör değişimlerinden belirlenir. Yüzdelikler sıralandı. Dış eğitim çevrimleri üç iç gruba ayrıldı. Her iç grubun artıkları diğer iki grupta eğitilen modellerden geldi. Bu artıklarla normal ve rastgele değişime uğratılmış gerilimlerin göreli sıklıkları hesaplandı. Ölçek, tahmin aralığının ilgili yarısı ve en az 0,75 birimdir. Bölmeler mutlak ölçekli hatayı ve aralık genişliğini birlikte kullanır.

Beş ana grubun temiz kontrol güncellemelerinde nominal %80 aralık 5884/8164 (%72,07) kapsama verdi. Beklenenin altında kaldı. interval ikinci çekilişte 6989/8577 satırı yakalarken aynı zamanlardaki temiz kontrollerde 3014 alarm verdi. [Kontrol kapsamı](audit/coverage.csv) ve [eğitim grupları](audit/inner.csv).

## 2. CUSUM ve SPRT

Her yeni ölçümde sentetik değişim ve normal durum için tahmin edilen olasılıkların log oranı −3 ile 3 arasında sınırlandı. CUSUM önceki birikime log oranını ekleyip 0,15 düşer ve sıfırın altına inmez. SPRT uyarlaması log oranlarını toplar. −2,3 veya 4,5 sınırına ulaşınca sonraki güncellemede yeniden başlar. Her iki yöntem çevrim başında ve güç 1000 altına düştüğünde sıfırlanır. Sabit karşılaştırmada üst eşik 4,5. Skorlar bağımlı ve tahmin edilmiş olduğundan teorik hata garantisi yoktur.

high, önceki strictest alarmlarını korur. Ek başlangıç için evreye göre biriken skorun normal doğrulamadaki sürücüye özgü %99,5 yüzdelik ile 3'ün büyüğünü bir puandan fazla aşması, sinir ağı güven koşulu ve ortalama skorun 2'yi geçmesi gerekir. Ek alarm en fazla üç güncellemede destekle uzatılır. Birincil check ise hard_filter eklemelerini CUSUM > 1 ve pozitif anlık log oranıyla sınar.

high ilk çekilişte 4460/8381, ikincide 4748/8577. İkinci çekilişte strictest'e göre 119 ek satır, iki kural için de eşlenmiş zamanlarda 39 temiz alarm. Aynı modda çevrimleri iki sürücüyle birlikte 5000 kez yeniden örnekleyen [bootstrap](audit/intervals.csv) farkı +1,39 yüzde puan, %95 aralık +0,81 ile +2,08. Model seçimi ve yeniden eğitim belirsizliği dahil değildir. %74,18'i geçmek için aynı paydada en az 6363 yakalama gerekir.

## 3. Hareket evreleri

Konumun mutlak adımı önceki adıma göre 12 birimden fazla artarsa hızlanma, 12'den fazla azalırsa yavaşlama kabul edildi. Diğer güncellemeler düşük hız değişimi grubunda. Evre bazlı sıklıklar genel dağılıma doğru 90 gözlem ağırlığıyla yumuşatıldı. global → phase karşılaştırmasında ikinci çekilişte %58,68 → %60,63, etiketli ihlal 15 → 19. Eşlenmiş kontrol farkını çıkarınca kazancın güven aralığı sıfırı içeriyor.

| İkinci çekiliş | high yakalama | strictest'e ek |
|---|---:|---:|
| Düşük hız değişimi | 3605/6000 | 58 |
| Hızlanma | 500/1190 | 29 |
| Yavaşlama | 643/1387 | 32 |

[Hareket dökümü](diagnosis/phase.csv) ve [sürücü sonuçları](results/new/drives.csv). Hızlanmada ortanca tahminin temiz kontrol mutlak hatası yaklaşık 5,52 birim, düşük hız değişiminde 0,98 birim. Bu fark sonraki geliştirme için öncelikli adaydır.

## 4. HR ve HL gücü

Raylar için eş ray güç oranı ve altı geçmiş güncelleme kullanılarak ayrı modeller eğitildi. Eğitimde 0,63–0,85 ve 1,15–1,37 aralıklarından çarpanlar çekildi. Yeni gain kuralı iki ardışık skoru ve önceki ray modelinin desteğini aradı. Ana grup güç recall artmadı, 10 ayrımda etiketli yanlış alarm sınırı aşıldı. Optimize group1 içinde HR ×0,7 değişiminde 1/20, HL ×1,3 değişiminde 6/11 yakalandı. [Güç dökümü](audit/power.csv).

high ana grup güç sonuçları standart 437/508, optimize 400/447. Son blokta 267/319 ve 180/218. Güç pozitifli 44 ayrımın 9'unda %80 aşılmadı. Ana grup F1 %94,41 ve %90,82, son blok %91,90 ve %94,22. [Katlar](results/new/split.csv), [özet](results/new/protocol.csv), [ihlaller](audit/exceptions.csv).

## Tekrar üretim

Önceki crossfit ve bağımlı deneylerin yerel skorları gerekir. .venv-review ortamında bu dizinde boş çıktı klasörleriyle ilk üretim sırası aşağıda. Son komut mevcut dosyaları koruyarak ayrı dizinde tekrar değerlendirme yapar.

```text
python fit_all.py scores
python policy_seq.py dev
python evaluate_seq.py results
python audit_seq.py
python phase_report.py
python audit_seq.py --replay
```

İç ve dış çevrim ayrılığı, önek, çevrim sıfırlama ve müdahale öncesi eşitlik sınandı. Beş arşiv kuralının sonuçları doğrulandı. Son blok modelleri tekrar eğitildi. İki modun son blok ve iki çekiliş skorları ile yeniden üretilen doğrulama ve sonuç tabloları birebir eşleşti.
