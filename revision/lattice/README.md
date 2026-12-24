# Tam sayı sensörlerle ray güç deneyi

**Sonuç** — guard_cusum optimize group1 ile block4 güç hedeflerini iki etiket düzeninde de geçti. 46 ayrımın hiçbirinde FPR %1'e ulaşmadı. Standart block3 hedefi açık. Girişte 18 sensör en yakın tam sayıya yuvarlandı. Zaman damgası hareket izleme için özgün hassasiyette tutuldu. Kesirli sensör artığı, ham ölçümle fark, anomali başlangıcı, türü ve test çevriminin normal karşılığı karar girdisi olmadı.

| Optimize | Etiket | Güç TP / pozitif | Güç recall | FP / negatif | Genel F1 |
|---|---|---:|---:|---:|---:|
| group1 | Özgün | 34/38 | %89,47 | 21/2846 | %87,44 |
| group1 | Kaydırılmış | 33/38 | %86,84 | 21/2837 | %86,91 |
| block4 | Özgün | 198/218 | %90,83 | 18/3817 | %72,18 |
| block4 | Kaydırılmış | 195/218 | %89,45 | 22/3817 | %71,34 |

Maksimum FPR eşlenik özgün destekte %0,8783, kaydırılmışta %0,8803, tüm özgün satırlarda %0,9048, ayrı temiz kontrolde %0,3775. Güç pozitifli 44 ayrımın 30'unda her bir etiket düzeni ayrı ayrı %80'i geçti. İki ayrımda güç pozitifi yok. Ölçüt, güç çevrimlerindeki pozitif ölçümlerde herhangi bir sistem alarmı. group1 üç güç çevrimi içeriyor. HR 104 iki hedef ayrımda da var. group1 içinde her iki düzende 20/20 yakalandı. HR 5 için 7/7 ve HL 76 için 7/11 ile 6/11. Standart block3'te HL 73 her iki düzende 17/23, HL 74 ise 0/11. Toplam 17/34. Önceki dual burada 23 ve 22 isabet vermişti.

## Yöntem ve sınırlamalar

- İlk iki taramada güncel ve geçmiş iki farklı ray durumuna bakıldı. group1 kaydırılmış hedefinde en fazla 30/38 görüldü. [İlk deney](protocol.md), [ikinci deney](phase.md) ve [birikimli deney](cusum.md) ayrı saklandı.
- Tam sayı HR/HL güç ve gerilim ilişkisi için 32768 modunda olası çarpımların tablosu normal eğitim verisiyle uyduruldu. Bu fiziksel bir yasa olarak doğrulanmadı. Yakın gerilimle uyumsuzluk her ayrı güncellemede hesaplanıyor. İki ray hareket ederken, ilgili gerilim 40 üzerindeyken eğitim normalinin %95 yüzdeliğini aşan sapma birikiyor. Durunca sıfırlanıyor. Karar sınırı eğitim normalinin %99,9 yüzdeliği. Güç aralığı dışındaki satırlar ayrıca işaretleniyor. Eğitimdeki en yüksek gerilime göre 2048 veya 4096 aday kullanılıyor.
- Birleşik karar, joint güç skorunun düşüş denetimini, hareketin sürüp sürmediğini ve ray alarmını kullanıyor. Tüm bileşenler o an ve geçmişle sınırlı. Model uyumu eğitim çevrimlerinde, eski güç eşiği doğrulamada. Normal test eşleri yalnız kontrol ve stres için. Özgün y[t] ve önceye alınmış y[t+1] aynı tahminlerle puanlandı. İki değerlendirmede de çevrim sonu çıkarıldı. Tam özgün destek ayrıca kayıtlı.
- Beş ayrık grubun F1'i optimize özgün %87,18 ve kaydırılmış %86,42, standart %91,37 ve %90,83. Standart kaydırılmış grup güç recall 404/508 (%79,53). Yeni bileşen aynı sade tabana göre optimize güç isabetini 395 → 416 ve 389 → 411'e çıkardı. Önceki kapsamlı dual sisteminin bazı konum ve gerilim bileşenleri sade tabanda yok. Dolayısıyla optimize son blokta genel F1 önceki %88,81 ve %86,79'un altında.
- İkincil dual_cusum eski kapsamlı skorlarla son blokta %90,89 ve %88,93 F1 sağladı, en yüksek eşlenik FPR %0,987 oldu. Bu kolun bütün eski bileşenleri tam sayıdan yeniden eğitilmedi. Tam sayıyla doğrulanmış ana sonuç olarak yalnız guard_cusum kullanılmalı.
- Önceki çevrim hataları ve ilk taramalar bu yöntemin geliştirilmesinde incelendi. Test etiketleri doğrudan karar veya kat içi kalibrasyon girdisi olmasa da yöntem seçimi açısından bu testler bağımsız değil. Eşiklerin yeni sahada korunacağı iddia edilemez.

## Stres ve denetim

Son blokların normal HR/HL sinyallerinde 24 satırlık yeni pencereler. Tam sayıya yuvarlama ve 0–32767 aralığına kırpma sonrası gerçekten değişen satırlar sayıldı. [Birleşik model](stress_full.csv) çarpanda 1597 → 1690/2155, sabit sapmada 1595 → 1680/2155, kademeli değişimde 1724 → 1739/2065. Bunlar aynı kaynak çevrimlerini kullanan yeni çekilişler. cusum/stress.csv yalnız ek bileşendir. Tek başına sürekli kazanç deneyinde 108/2155 yakaladı. Yüksek duyarlılık birleşik sisteme ait.

[Doğrulanmış katlar](verified/folds.csv) · [Grup sayımları](verified/pooled.csv) · [Çevrimler](cusum/cycles.csv) · [Model karşılaştırması](cusum/summary.csv)

Depo kökünde .venv-review ile boş çıktı dizinlerine sırasıyla evaluate.py, phase.py, cusum.py, rebuild.py, stress.py, verify.py çalıştırılır. Önceki dual, joint, specialists ve Data gerekir. Geçerli sonuçlar üzerine yazılmaz. rebuild.py beş modelin her birini her ayrımda yeniden eğitir. verify.py arşiv skorlarını ve eşikleri tam eşitlikle kontrol eder, erken kesilen akış ve son çevrim için kararları karşılaştırır ve 46 × 3 sonucu tekrar hesaplar. verified içindeki NPZ dosyalarında test indeksleri, taban, ek alarm, birleşik karar, model parametreleri ve temiz kontroller yer alır.
