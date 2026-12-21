# Çevrim bazlı gerilim tahmini ve alarm doğrulama

0e34b8b tabanında kararlar [ce6b204 planı](protocol.md) ile puanlama öncesinde kaydedildi. 26 kuralın hiçbiri hedefleri birlikte sağlamadı. Birincil hard_filter 45 ayrımda %1 altında kaldı, bir ayrımda sınırı aştı. İkincil strictest daha önce tanımlanmış olup tüm yanlış alarm kontrollerini geçenler arasındaki en yüksek gerilim sonucudur. Canlı akış değiştirilmedi.

| Kural | İlk çekiliş | İkinci çekiliş | En yüksek etiketli FPR | En yüksek temiz FPR | Etiketli ihlal |
|---|---:|---:|---:|---:|---:|
| pair_only | %50,60 | %52,72 | %0,978 | %0,633 | 0/46 |
| voted | %56,90 | %58,18 | %1,109 | %0,740 | 2/46 |
| hard_filter | %56,63 | %57,60 | %1,109 | %0,662 | 1/46 |
| strictest | %52,07 | %53,97 | %0,978 | %0,662 | 0/46 |
| wide | %81,53 | %80,16 | %15,247 | %16,277 | 46/46 |

[İlk çekiliş](results/old/comparison.csv) ve [ikinci çekiliş](results/new/comparison.csv) aynı kronolojik son bloktaki çevrimlerde farklı sentetik müdahaleler kullanıyor. Her birinde 540 müdahale var. İlgili sürücünün gücünün en az 1000 olduğu ve geriliminin gerçekten değiştiği satırlardaki sistem alarmı ölçüldü. Alarm hangi sürücünün bozulduğunu göstermiyor. Etiketli normal satırlar ve eşlenmiş temiz kopyalar ayrı FPR paydalarıdır. 46 ayrım örtüşür. İki çekiliş ve katlar önceki çalışmalar boyunca incelendi. Bu yüzden sonuçlar keşifseldir.

## 1. İkinci aşama sınıflandırıcı

Her dış eğitim kümesi üç çevrim grubuna ayrıldı. Her grubun gerilim tahmini kalan ikisinden üretildi. İkinci model normal ve altı sentetik kopya üzerinde anlık değişimi sınıflandırdı. Girdiler tahmin artığı, hareket, ürün tutarlılığı ve beş geçmiş güncellemeyi içeriyor. Son tahmin modeli tüm dış eğitim çevrimlerinde yeniden eğitildi. [İç bölmeler](audit/inner.csv) ve [doğrulama](selection/validation.csv) kayıtlı.

hard_filter, pair_only alarmlarını korur. voted eklemelerinde en az bir yüksek güçlü sürücüde zor negatifli sınıflandırıcı skoru 1'i geçmelidir. strictest ise joint alarmlarını korur ve voted eklemelerinde skor > 3, mutlak tahmin hatası > 0,5 arar. Bunlar farklı baz kurallar kullandığından aradaki fark bütünüyle eşiğe bağlanamaz.

İkinci çekilişte hard_filter 4940/8577. strictest 4629/8577, pair_only 4522/8577. Son iki kuralın eşlenmiş temiz kontrol pencerelerinde 39'ar alarm var. İlk çekilişte strictest 4364/8381, pair_only 4241/8381. İkinci çekilişte kazanç +1,25 yüzde puan. Mod içinde çevrimleri iki sürücüyle birlikte 5000 kez örnekleyen [eşlenmiş bootstrap](diagnosis/secondary.csv) %95 aralığı +0,72 ile +1,77 puan. Aralıklar aday seçimi ve eğitimin tekrarlanma belirsizliğini kapsamaz. wide ikinci çekilişte 6875 yakalama yanında aynı zamanlardaki temiz kontrollerde de 1513 alarm verdi.

## 2. Beklenen gerilim

LightGBM mutlak hata kaybıyla güç ve hareketten hesaplanan yaklaşık gerilimin düzeltmesini öğrenir. Girdi matrisine gerilim kanalları alınmaz. Yenileme zamanları mevcut sistem gibi herhangi bir sensör değişiminden belirlenir. Temiz doğrulama güncellemeleriyle ağırlıklandırılan ortalama mutlak hata 5,72'den 1,66'ya indi. Bu bağımsız test hatası değildir. [Kat ve sürücü hataları](results/calibration.csv).

Aynı sınıflandırıcının tahminsiz no_reg ve tahminli plain sürümleri, kendi temiz doğrulama skorlarının %99,5 yüzdeliğiyle karşılaştırıldı. İkinci çekiliş %62,28 → %62,60. Etiketli ihlal 20 → 19. [Eşlenmiş farkın aralığı](audit/intervals.csv) −0,63 ile +1,22 yüzde puan arasında. Tahmin hatasının düşmesi, gerilim recall kazancını tek başına kanıtlamıyor.

## 3. Zor negatifler

İlk sınıflandırıcının temiz eğitim skorlarında üst %4'e giren gözlemler 10 kat ağırlıkla yeniden eğitildi. Bu seçim eğitim içi sınıflandırıcı puanından yapılır. Testteki alarm örnekleri eğitime verilmedi. Aynı ek alarm koşulunda plain_filter → hard_filter ile ikinci çekilişte %57,84 → %57,60 ve ihlal 2 → 1. Optimize check0 30/3041 ile geçti. Optimize fresh2 34/3066 ile geçmedi. pair_only'a göre 27. çevrimde bir ve 94. çevrimde üç ek yanlış alarm var. [Çevrim incelemesi](diagnosis/alarm_sources.csv). Bu çevrimlere özgü istisna yazılmadı.

## 4. HR ve HL gücü

Ayrı sınıflandırıcı %65–75 ve %125–135 ölçeklenmiş güç, hareket ve eş ray tutarlılığı üzerinde eğitildi. rail_safe iki güncellemede destek aradı. Standart ana grupta 437/508 → 439/508, optimize 400/447 değişmedi. En yüksek etiketli FPR %0,987. %80'i aşmayan güç ayrımları 9'dan 8'e indi. Bu kol strictest ile birleştirilmiş sayılmamalı.

strictest ve hard_filter için standart ve optimize ana güç %86,02 ve %89,49, son blok %83,70 ve %82,57. Güç pozitifli 44 ayrımın 9'unda hedef sağlanmadı. Optimize group1 14/38. strictest genel grup F1 %94,41 ve %90,88. Son blok F1 %91,90 ve %94,22. [Toplamlar](results/new/protocol.csv), [istisnalar](audit/exceptions.csv), [sürücüler](results/new/drives.csv).

## Tekrarlama

Önceki hierarchy ve bağımlı deneylerin yerel skorları gerekir. .venv-review ortamında bu klasörde ilk üretim sırası aşağıdadır. Yerel ara dizinler Git dışında. Dolu sonuçları değiştirmeden doğrulama için son komut kullanılır.

```text
python fit_all.py full
python policy_x.py selection
python evaluate_x.py results
python audit_x.py
python diagnosis_x.py
python audit_x.py --replay
```

Eğitim, kalibrasyon ve sınama çevrimlerinin ayrılığı, önek ve çevrim sıfırlama, müdahale öncesi eşitlik, dört arşiv kuralı ve yeniden üretilen tablolar kontrol edildi. Tahminsiz sınıflandırıcı eklenmeden ve eklendikten sonra 70 dosyanın beş ortak skor kanalı birebir eşleşti.
