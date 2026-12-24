# Güç ölçümlerinin çözünürlüğü ve alarm başarısı

**Karar** — Arşivdeki güç alanlarında gözlenen ondalık değerleri veri kalitesi uyarısı olarak ayrıca raporla. Fiziksel arıza algılama başarısı için önceki sistemi referans tut. Ana deney grid, önceki mixed_guard0.8 alarmı veya herhangi bir güç alanında eğitim normalinde görülmeyen kesirli değer varsa uyarır. Mesafe toleransı 10⁻⁷. Hiçbir kaydırma tahmine uygulanmadı.

| Optimize ayrım | Etiket | Eski güç | Ek kontrolle güç | FPR | F1 değişimi |
|---|---|---:|---:|---:|---:|
| group1 | özgün | 14/38 | 33/38 (%86,84) | 25/2846 | %88,81 → %90,47 |
| group1 | kaydırılmış | 12/38 | 34/38 (%89,47) | 23/2837 | %87,47 → %90,20 |
| block4 | özgün | 176/218 | 208/218 (%95,41) | 22/3817 | %88,81 → %91,82 |
| block4 | kaydırılmış | 171/218 | 209/218 (%95,87) | 24/3817 | %86,79 → %91,47 |

group1 yalnız üç güç çevrimi içeriyor. Özgün hedefte çevrim 5 (HR) 7/7 kaldı. 76 (HL) 6/11'den 11/11'e, 104 (HR) 1/20'den 15/20'ye çıktı. 104 son blokta da yer alıyor ve önceki sistem burada 0/20 yakaladı. İki ayrım birbirinden bağımsız değil. Bu ölçüt güç çevrimlerindeki pozitif satırlarda sistemin herhangi bir alarm vermesini sayar.

## Genel sonuçlar

- Eşlenik desteklerde en yüksek FPR özgün 21/2278 (%0,922), kaydırılmış 36/3837 (%0,938). Son satırları içeren tam özgün destekte en yüksek 27/2859 (%0,944). Temiz kontrol en fazla %0,662. Tüm 46 ayrım her kontrolde %1 altında.
- Özgün beş ayrık grup F1 standart %94,40 → %94,92, optimize %89,27 → %89,77. Kaydırılmış F1 %93,34 → %94,39 ve %88,02 → %89,33. Özgün yanlış pozitif sayısı standartta 74 → 102, optimized modda 73 → 106. Kaydırılmışta iki modda da sayı değişmedi.
- Güç bulunan 44 ayrımın 43'ü iki düzende de %80 üstünde. Standart block3 26/34 ve 27/34. İki ayrımda güç pozitifi yok.

## Sızıntı ve genelleme sınırı

Normal eğitim çevrimleri ile doğrulama ve test çevrimleri ayrık. Yeni kontrol yalnız altı mevcut güç kanalını ve eğitim normalinden hesaplanan tam sayı bilgisini görüyor. Testin normal karşılığı yalnız kontrol ve ayrı stres testi için kullanıldı. Çevrim türü, etiket ve bir sonraki ölçüm alarm girdisi olmadı. Eşlenik kıyas için iki tarafta çevrim sonu atıldı. Eski tahminler aynı kaldı. Daha önce incelenmiş hatalardan hareket edildiği için sonuç keşifseldir. Üretimden kalan sayısal iz hedefe kestirme yol sağlayabilir. Özellikle farklı hassasiyette bir sensör sağlıklı olsa bile alarm üretebilir.

Yeni çekilişte son blok normal çevrimlerine 24 satırlık güç değişimleri uygulandı. Ek grid kontrolü tek başına ham 4024/4024, tam sayıya yuvarlanan 0/4023, temiz 0/58818. Payda gerçekten değişen satırları sayar. Bu, kuralın tanımının sonucudur. Pencereler yeni, kaynak çevrimler eski. Bağımsız saha kanıtı yok. rounded satırı yalnız ek girişin yuvarlanmasını sınar, tüm sistemi yeniden eğitmez.

Ek tam sayı LightGBM deneyi her ayrımda normal eğitim çevrimlerini referans ve sentetik eğitim için ikiye ayırdı. HR ve HL için yeni durum ve önceki iki durumu kullandı. Ters kazanç ve modüler uyumluluk adayları ampirik özelliklerdir. Doğrulama sınırıyla hedef katlarda ilave isabet olmadı. Özgün 2 ve kaydırılmış 6 ayrımda FPR eşiği aşıldı. persistent karşılaştırması da başarısız. Teste göre ayar değiştirilmedi.

## Tekrar

Depo kökünde .venv-review ile verify.py çıktıları geçici dizinde yeniden üretir ve 138 ana sayımı bağımsız kontrol eder. run.py ve integer.py yalnız boş çıktı konumunda çalışır. İlk stres çalıştırmasının tür hatası öncesi üç dosya results altında kalmışsa kullanılmaz. Geçerli çıktılar evaluation ve integer altındadır. Önceki dual dizini, joint skorları, specialists/provenance.csv ve Data gerekir.

[Deney planı](protocol.md) · [Kıyas](evaluation/summary.csv) · [Tüm katlar](evaluation/folds.csv) · [Çevrimler](evaluation/cycles.csv) · [Grup sonuçları](evaluation/groups.csv) · [Stres](evaluation/stress.csv) · [Tam sayı modeli](integer/folds.csv)
