# Gerilim alarmı, sürücü kalibrasyonu ve güç hataları

Başlangıç 07baf5f. [Karar planı](protocol.md) ve 24 seçenek 118c252 ile sabitlendi. Üç hedef aynı anda sağlanmadı. Birincil voted, son blok doğrulamasında iki modda da joint'e ek yanlış alarm üretmeyen adaylar arasından seçildi. İki test çekilişi önceki deneylerde kullanıldığından sonuçlar keşifseldir. Sınama sonuçlarına göre kural veya alarm kotası değiştirilmedi.

| Kural | İlk çekiliş | İkinci çekiliş | En yüksek etiketli FPR | Etiketli FPR ≥ %1 |
|---|---:|---:|---:|---:|
| hybrid | %74,18 | %73,59 | %5,895 | 45/46 |
| joint | %49,95 | %52,27 | %0,978 | 0/46 |
| pair_only | %50,60 | %52,72 | %0,978 | 0/46 |
| voted | %56,90 | %58,18 | %1,109 | 2/46 |
| wide | %80,34 | %79,77 | %15,601 | 46/46 |

Gerilim ölçütü, müdahalede değişen ve gücü en az 1000 olan satırlarda sistem alarmı. Sürücüyü doğru teşhis ettiğini göstermez. İlk çekiliş 8381, ikinci 8577 uygun satır içerir. Her iki çekiliş 540 müdahale ile aynı saha çevrimlerini kullanır. [İlk](results/old/comparison.csv) ve [ikinci](results/new/comparison.csv) çekiliş ayrı raporlandı. Eşlenmiş temiz kontrol ve etiketli normal satırlar için iki FPR ayrı hesaplandı. [Birleşik ihlaller](audit/constraints.csv) en az birinin sınır dışı kaldığı ayrımları sayar.

## 1. Güven ve tekrar

Aynı skor ve alarm süresinde ikinci çekilişte iki koşul birlikte %52,27, yalnız tekrar veya güçlü uyumsuzluk (pair_only) %52,72, yalnız güven %61,13, ikisi kaldırılınca %62,88. Etiketli ihlal sayıları sırasıyla 0, 0, 8, 12. Daha büyük kayıp tekrar koşuluyla ilişkili. Geliştirmede optimize BLO'da da iki koşul birlikte %39,29 iken yalnız güven %51,55 verdi. [Geliştirme verisi](dev3/validation.csv).

pair_only, tüm yanlış alarm kontrollerini geçenler arasında gözlenen en yüksek ikinci çekiliş sonucudur. Birincil seçim değildir. 4522/8577 ile joint'e kıyasla 39 ek satır, iki kuralda da eşlenmiş pencerelerde 39 temiz alarm. 5000 eşlenmiş çevrim bootstrap tekrarında farkın %95 yüzdelik aralığı +0,18 ile +0,79 yüzde puan. İki sürücü birlikte ve modlar ayrı örneklendi. [Aralıklar](audit/intervals.csv) eğitim ve çoklu seçim belirsizliğini kapsamaz.

## 2. Hiyerarşik eşik

Temiz doğrulamadaki yüksek güçlü güncellemelerde %99,5 ampirik yüzdelik önce tüm sürücülerde, sonra sürücüde, son olarak hareket bandında hesaplandı. Sürücü eşiği 250 gözlem ağırlığıyla genel eşiğe, bant eşiği 150 gözlem ağırlığıyla sürücü eşiğine yaklaştırıldı. Bu ampirik bir yöntemdir. Güncellemeler bağımsız sayılmadı ve %1 garantisi verilmedi. [Eşikler](results/calibration.csv).

İkinci çekilişte global → hier %58,34 → %61,42. Optimize BLO %54,55 → %59,82. Bununla birlikte BLO eşlenmiş temiz alarm sayısı 4 → 46. Etiketli ihlal 22 → 23. Güvenle birleştirilen voted için optimize check0'da 32/3041 ve fresh2'de 34/3066 görüldü. %1 altı için sırasıyla 2 ve 4 daha az yanlış alarm gerekirdi. dual sadece optimize fresh4'te 35/3113 ile sınırı aştı. [Katlar](results/new/split.csv).

## 3. Başlangıç ve devam

Her sürücü için iki LightGBM modeli aynı sentetik değişim hedefini öğrendi. Başlangıç dalı anlık tutarlılık ile son hareket ve güç farkını kullanır. Devam dalı beş geçmiş güncellemeyi de görür. Ayrı olay başlangıcı etiketi kullanılmadı. Eğitimde değişim şiddeti %1,8–4,3 aralığında üretildi. Temiz kopya ve altı bozulmuş kopya yalnız eğitim çevrimlerinden. İkinci çekilişte instant %66,68, sequence %60,01. Aynı birleşik skorla devam kapalıyken %57,53, devam açıkken %61,42. İhlaller 13'ten 23'e çıktı. voted iki skoru 0,35 ve 0,65 ağırlıkla birleştirip güven ve önceki sinir ağı kanıtını arar. joint alarmları korunur.

## 4. Optimize BLO ve tekil güç hataları

İkinci çekilişte optimize BLO için voted 1324/2387, tek birim değişimde 463/1077, daha büyük farklarda 861/1310. pair_only 1159/2387. [Sürücüler](results/new/drives.csv).

voted ve pair_only için ana beş grup güç sonuçları standart 437/508 ve optimize 400/447. Son blok sonuçları 267/319 ve 180/218. İkisinde de güç pozitifli 44 ayrımın 9'unda %80 aşılmadı. Optimize group1 içinde HR sabit ilave 7/7, HL ×1,3 değişimi 6/11, HR ×0,7 değişimi 1/20. Bu üç çevrimde etiket kayması bilgisi yalnız hata analizi için kullanıldı. Satır etiketleri kaydırılmadı. [Çevrim dökümü](audit/power.csv).

## Tekrarlanabilirlik

İlk üretimde içe aktarılan klasör değişkeni nedeniyle 46 eski ara skor dosyasına yazıldı. Başlangıçta temiz olan bu dosyalar 07baf5f üzerinden geri yüklendi ve fark olmadığı doğrulandı. Yeni klasör adı ayrıldı. İkinci eğitimden çıkan 70 tahmin dizisi ilk üretimle aynı. Eski dört kuralın çevrim, stres ve kat sonuçları birebir doğrulandı. Eğitim, doğrulama ve sınama çevrimleri kesişmiyor. Önek, çevrim başlangıcı ve müdahale öncesi kontrolleri uygulandı. Aynı değerlendirme yeniden çalıştırıldı.

Önceki constrained ve bağımlı önbellekleri, .venv-review ve boş çıktı dizinleriyle ilk üretim sırası aşağıdadır. Var olan sonuçları karşılaştırmak için yalnız son komut yeterli.

```text
python fit_all.py scores
python policy_h.py dev3
python evaluate_h.py results
python audit_h.py
python audit_h.py --replay
```
