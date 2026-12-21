# HRSS yüksek güçte gerilim deneyi

0161750 üzerinden ayrı dalda yürütüldü. Kararlar ve doğrulama tablosu be791a3 ile sınama ölçümlerinden önce kaydedildi. [Protokol](protocol.md) kapsamındaki üç hedef birlikte sağlanmadı. Canlı karar sistemi değişmedi.

## Sonuçlar

Ölçüm birimi, sentetik müdahalede ilgili sürücünün geriliminin gerçekten değiştiği ve gücün en az 1000 olduğu satırdır. Alarm tüm sistem içindir. Sürücü teşhisi ölçülmez. Her çekilişte son kronolojik blok üzerinde 540 müdahale var. Önceki çekilişte 529, yenisinde 531 müdahalede uygun satır oluştu. FPR ayrı olarak etiketli veri içindeki normal satırlarda ölçülür. İki çekiliş aynı çevrimlere dayanır, FPR iki kez sayılmaz.

| Kural | Önceki 8381 satır | Yeni 8577 satır | En yüksek FPR | ≥ %1 ayrım |
|---|---:|---:|---:|---:|
| hybrid | %74,18 | %73,59 | %5,895 | 45/46 |
| strict | %48,74 | %50,75 | %0,878 | 0/46 |
| cycle5, birincil | %59,52 | %60,08 | %1,696 | 7/46 |
| joint, ikincil | %49,95 | %52,27 | %0,978 | 0/46 |

[13 kuralın karşılaştırması](results/new/comparison.csv) ve [önceki çekiliş](results/old/comparison.csv). En yüksek eşlenmiş temiz kontrol FPR değeri joint için %0,565, cycle5 için %1,244. joint en dar marjı optimized fresh2 üzerinde 30/3066 ile sağladı. Bir ek yanlış alarm sınırı aşar. cycle5 için [yedi aşımın](diagnosis/violations.csv) altısı optimize modda. En yüksek aşım 52/3066, sınır altında kalmak için gereken azalma 22 satır. Testte bu sayılara göre alarm kesilmedi.

joint, strict üzerine yeni çekilişte 130 ek satır yakaladı. Aynı çevrimlerin eşlenmiş temiz kopyalarında ilgili zamanlarda 36 yerine 39 alarm vardı. Mod içindeki çevrimleri her iki sürücü için birlikte 5000 kez yeniden örnekleyen [yüzdelik bootstrap](audit/intervals.csv) ile fark +1,52 yüzde puan, %95 aralık +0,97 ile +2,08. Aday seçimi ve yeniden eğitim belirsizliği bu aralığa dahil değil. Önceki çekilişte hybrid için 6217 yakalamanın 436'sında aynı zaman aralığındaki temiz kontrolde de alarm var. Bu nedenle ham recall tek başına müdahalenin etkisini göstermez.

### Güç ve F1

joint ana beş grup toplamında standart güç 437/508 (%86,02), optimize 400/447 (%89,49). Son blokta 267/319 (%83,70) ve 180/218 (%82,57). Ana grup F1 %94,45 ve %90,88, son blok F1 %91,90 ve %94,22. Güçte her kat %80'i geçmiyor. Optimize group1 sonucu 14/38. Güç pozitif satırı bulunmayan ayrımlarda recall tanımsız. [Katlar](results/new/split.csv) ve [toplamlar](results/new/protocol.csv).

## Dört deney

1. [Neyman–Pearson yaklaşımından](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/) esinlenen deneysel kayıp. TCN ve GRU kanıtlarına ek olarak 10 güncellemeli geçmişten özetler alan küçük ağlar eğitildi. Üç başlangıç geçişinden sonra temiz eğitim güncellemelerinin %0,4 eşiğini aşmasına göre ceza katsayısı güncellendi. 80'den az gözlemde sürücü havuzu kullanıldı. Ceza düzgünleştirilmiş marj üzerinden hesaplandı. Bu hedef satır FPR garantisi vermez. Sabit sıfır eşiğinde bce → np ile ana grup yanlış alarm toplamı 1451 → 667, yeni gerilim %69,05 → %64,95. [Eğitim sonu](audit/training.csv).
2. [Konformal kalibrasyon](https://arxiv.org/abs/2107.07511) için her sürücü ve hareket bandında uygun temiz doğrulama çevrimlerinin maksimum skorları kullanıldı. Hareket ayrımı 110. Sıra ceil((n+1)(1−α)), sıra yoksa eşik sonsuz. 0–23 çevrim bulundu. %1 için en az 99 gerektiğinden cycle1 ek alarm üretmedi. cycle5, α=%5 ile kısmen etkinleşti. Ayrı bantlar, alarm sürdürme ve zaman kayması nedeniyle birleşik sistemin satır FPR'si için kapsama iddiası yok. cycle5 son blok doğrulamasından seçildi.
3. Her geçiş sonrası normal eğitim skorlarının üst yaklaşık %2,5'i tekrar örneklendi. np → iterative ile 667 → 552 ana grup FP ve %64,95 → %64,33 yeni gerilim ölçüldü.
4. BLO hareket ve güçten türetilen gerilim tahminlerinin farkları ve yaklaşık akım eklendi. Bunlar fiziksel ölçüm yerine kullanılan tahminlerdir. iterative → physics ile yeni gerilim %64,33 → %67,62, FP 552 → 718. Girdi boyutu ve ağ parametre sayısı da değişti.

joint, np, iterative ve physics ortalamasına geçmiş TCN/GRU kanıtını ekleyip güven ve tekrarlı uyumsuzluk koşullarını birlikte arar. strict alarmları korunur. [Sürücü sonuçları](results/new/drives.csv) içinde en zayıf joint hücresi optimize BLO (%48,26). [Basamak ayrımında](diagnosis/gap.csv) tek basamakta 1524/3591, daha büyük farklarda 2959/4986 yakalandı. hybrid ile net farkın 1149/1829'u büyük değişimlerde. Sonraki kontrollü deneyde güven ve tekrar koşullarının ayrı ayrı engellediği başlangıçlar yalnız geliştirme verisinde incelenmeli.

## Denetim ve tekrar

Eğitim, doğrulama ve test çevrim kümelerinin kesişmediği 46 ayrımda kontrol edildi. Eşikler temiz doğrulamadan hesaplandı. Önek ve çevrim sıfırlama kontrolleri, müdahale öncesi eşitlik, eski hybrid denemelerinin ve strict ile hybrid kat tablolarının eşitliği sınandı. Son blok modelleri tekrar eğitildi. Tahminler tolerans içinde, yeniden üretilen değerlendirme tabloları birebir eşleşti. Önceki çalışmaların test grupları tekrar kullanıldığı için bu keşifsel bir karşılaştırmadır. Yeni çekiliş yeni saha verisi sağlamaz.

Önceki mining ve bağımlı deney önbellekleri ile .venv-review gerekir. Yerel ağırlıklar ve ara skorlar Git dışında. Bu klasörde ilk üretim sırası aşağıdadır. Dolu çıktı klasörlerini korumak için mevcut çalışmada yalnız --refit ve --replay kullanılabilir.

```text
python common_np.py windows
python fit_all.py scores
python transfer.py
python policy_np.py dev
python evaluate_np.py results
python audit_np.py
python diagnosis.py
python audit_np.py --refit
python audit_np.py --replay
```
