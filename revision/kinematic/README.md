# Tam sayı ölçümleriyle HL güç ve son blok deneyi

**Karar** — 56 geliştirme ayrımında karşılaştırılan 38 seçenekten once_reset_watch seçildi. İlk aday early_time_watch optimize extra1'de %1,2794 FPR gördü. Seçimden sonra kural ve puanlama kodu kilitlendi, iki yeni ayrım açıldı. Tüm 58 ayrımın her birinde iki etiket düzeninde FPR %1 altında. Yeni bölmeler aynı kaynak çevrimlerinden geldiği için bu bir dış doğrulama değildir.

| Hedef | Önceki rail özgün → yeni | Önceki rail kaydırılmış → yeni |
|---|---:|---:|
| Standart block3 güç | 15/34 → 33/34 | 15/34 → 32/34 |
| Optimize block4 F1 | %86,75 → %92,20 | %85,07 → %90,60 |
| Optimize block4 güç | 194/218 → 198/218 | 189/218 → 195/218 |
| Optimize group1 güç | 33/38 → 34/38 | 32/38 → 33/38 |

**Sınırlar** — Eşlenik özgün en kötü FPR 31/3446 (%0,8996), kaydırılmış 34/3439 (%0,9887). Tam özgün destek en kötü %0,9246, ayrı temiz kontroller %0,5064. Optimize extra1'de kaydırılmış etikette tek ek yanlış alarm sınırı aşar. Güç bulunan 56 ayrımın 48'i özgünde ve 46'sı kaydırılmışta %80'i geçti. İki ayrım güç pozitifi içermiyor. Beş ayrık ana grup toplamında standart güç %85,43 ve %84,45, optimize %93,27 ve %91,95. Ayrımlar birbirleriyle örtüştüğü için 58 ayrım birlikte toplanmaz.

## Hangi bileşen etkili oldu?

Tek başına değişen ray gücünün önceki değerine göre %10'dan fazla sıçraması izlemeyi başlatabilir. Aynı kanalda bir önceki ölçümde de değişim veya yüksek gerilim sırasında eğitim normalinin %95 yüzdeliği üzerinde güç gerekir. Sonraki satırdan itibaren hareket, son güç kanıtı veya duruşa geçiş sinyali aranır. İzleme en fazla 32 satır sürer ve yeni bir desteklenmeyen tekil değişimde kesilir. Bu süre bir karar parametresidir. Algılayıcı gerçek enjeksiyon süresini veya başlangıcını almaz.

- Standart block3'te güç pozitifi yalnız iki HL çevriminden geliyor. 73 numaralı çevrim 22/23 ve 74 numaralı çevrim 11/11 ile 10/11. Kaydırılmış etikette izleme dalı kapatılınca 32/34 yerine 18/34 kalıyor. Bu kazanım karşılığında yanlış pozitif 28'den 30'a çıktı. Tekil güncellemeler sentetik üretim sürecine özgü olabilir.
- Kaydırılmış optimize son blokta bir önceki ham uyarının onayıyla 510 doğru ve 29 yanlış pozitif vardı. İzole konum değişiminden sonraki 7–40. ölçümler civarında, güncel sensör uyarısı veya eşik üstü güç yoksa hareket alarmını bastırmak yanlış pozitifleri 24'e indirdi. Ray izlemesi bir doğru pozitif daha ekledi. Bu takip gerçek zamanlıdır, geçmiş alarm zamanını geriye taşımaz.
- Önceki 46 ayrımın tam sayı skorları tekrar kullanıldı. Ek 10 ayrım ve yeni iki ayrımda her birinde dokuz model yeniden eğitildi. Hareket hesabında çevrim başında ilk değeri tekrarlayan özgün prior yöntemiyle yeniden hesaplama yapıldı. İlk denemede sıfırla başlatma tek satır uyumsuzluğu verdi. Bu yüzden yalnız dev ve validation geçerlidir. 56 eski fusion alarm dizisi ile birebir eşleşme ve 174 sayım kontrol edildi.

## Veri ayrımı ve yeni bölmeler

Tüm 18 sensör en yakın tam sayıya yuvarlanır. Zaman damgası korunur. Model ve referanslar eğitim çevrimlerinden, güç eşiği doğrulama çevrimlerinden gelir. Çevrim kimlikleri özellik değildir. Her akış başlangıcında geçmiş sıfırlanır. Kısaltılmış akışta ve yalnız test dizisinde karar eşitliği sınandı. Orijinal ve bir ölçüm önceki hedef aynı tahminden, çevrim sonu dışarıda tutularak puanlandı. y[t+1] yalnız değerlendirmede okunur. Temiz test eşleri yalnız kontrol ve stres içindir. Güç recall tek başına güç kanalının farklı olduğu çevrimlerdeki pozitif satırlarda herhangi bir sistem alarmını sayar.

318710 tohumuyla her modda yeni ilk kat puanlandı. Kural seçimi öncesi skorlar üretildi, yeni ölçütler kilitten sonra açıldı. Yeni standart ayrımda FPR %0,191 ve %0,274, güç recall %77,48 ve %75,68. Yeni optimize ayrımda FPR %0,283 ve %0,347, güç recall ikisinde de %81,97. Özellikle iki HL çevriminin kazanımı genellenmiş saha performansı olarak sunulmamalı.

## Sentetik stres

Eski fusion çekilişleriyle aynı koşullarda, yalnız gerçekten değişen satırlarda güç recall %76,21, konum %70,76, eşzamanlı konum %67,38, gerilim %85,76 ve eşzamanlı gerilim %77,45. Müdahalesiz kontrol %0,255. Müdahale içeren akışlarda değişmeyen satırların alarm oranı güçte %0,87 ancak konum %1,24, eşzamanlı konum %1,22, gerilim %1,21 ve eşzamanlı gerilim %2,16. Bu ayrı stres hedefi açık.

## Kanıtlar ve tekrar

[58 ayrım](audit/all58.csv) · [Eski ve yeni](audit/comparison.csv) · [Çevrimler](audit/cycles.csv) · [Adaylar](dev/summary.csv) · [Yeni bölmeler](validation/folds.csv) · [Stres](stress/summary.csv)

HRSS kökünde .venv-review Python ile boş çıktı konumlarında generate.py, score.py dev, score.py validation --new, stress.py ve audit.py çalıştırılır. frozen.txt ve locked.csv korunur. Önceki fusion ve lattice arşivleri, bağımlı kaynak kodları ve Data klasörü gerekir. Kilit kontrolü dosya baytlarına duyarlıdır.
