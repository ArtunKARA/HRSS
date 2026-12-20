# HRSS • Eşzamanlı ve düşük şiddetli bozulmalar

Önceki çalışma e5e4bab. Ana aday **stable**, yeni rastgele müdahale testi **holdout**. Gerçek arıza doğrulaması yapılmadı. Tüm ölçüler satır düzeyinde. Aynı çevrimleri defalarca kullandığımız için bunlar geliştirme sonuçlarıdır.

## 1. Eşzamanlı gerilim ve düşük şiddet

Şiddeti eğitim çevrimlerindeki kanalın 99. ve 1. yüzdelikleri arasındaki farkın %3'ü olarak tanımladık. Bu oran gürültünün standart sapmasını veya sabit kaydırmanın büyüklüğünü belirliyor. Tam sayı yuvarlamasından sonra gerçekten değişen satırları saydık. Her müdahale 32 satır. Herhangi bir sistem alarmı isabet sayıldı. Bu metrik cihaz teşhisi veya olay yakalama oranı değildir.

| %3 şiddet, eski pencere seti | Standart önce → sonra | Optimize önce → sonra |
|---|---:|---:|
| Eşzamanlı gerilim | %1,85 → %83,16 | %4,99 → %85,48 |
| Sabit gerilim kayması | %2,1 → %92,5 | %7,9 → %88,8 |
| Eşzamanlı konum | %9,60 → %78,74 | %11,05 → %75,14 |
| Sabit konum kayması | %10,8 → %80,4 | %19,9 → %85,8 |

[Önceki pencerelerin tekrarı](replay/summary.csv) · [Sonuçlar](stable/stress_summary.csv) · [Son gerilim testi](holdout/summary.csv) · [Cihazlar](diagnostics/drives.csv)

Eski eşzamanlı testte ilk değişim iki yenileme arasına denk gelebiliyordu. Yeni aligned_start protokolünde başlangıç da sensör yenilemesine bağlı. Gerilimde %71,00 ve %75,06, konumda %62,00 ve %61,05 elde edildi. Konum bu katı testte hedefin altında kaldı. stable/stress_summary.csv içindeki baseline sütunu ara guarded modelidir. Önceki sürümle kıyas için replay/summary.csv kullanın.

Son kural sabitlendikten sonra farklı pencereler ve gürültüyle tekrar yaptık. Tam eşzamanlı gerilim standartta 2501/3525, optimized modda 2919/3713. Değerleri eğitimden tahmin edilen gerilim basamaklarına da yuvarlayınca 778/2868 ve 503/3017. Yuvarlama hem genliği hem değişen satır sayısını etkiler. Ölçüm basamakları cihaz üreticisinden doğrulanmadı. Bu nedenle fiziksel olarak mümkün arıza iddiası yok.

## 2. Yöntem ve kontroller

İki LightGBM model çifti normal eğitim çevrimlerinde farklı büyüklük ve sürelerde müdahalelerle eğitildi. İlk çift konum ve gerilim için tekil güncelleme, güç, karşı ray, geçmiş değişimler ve normal eğitim durumlarına uzaklığı kullanıyor. İkinci çift yalnızca durum yenilemelerinde üretilen bozulmalardan öğreniyor. Önceki alarmı koruyoruz. Yeni karar için gerilim basamağı tutarsızlığı, yakın geçmişteki alarm durumu ve ikinci modelin kanıtını birlikte inceliyoruz. Konum için güç ve gerilim değişmeden hareket ya da iki rayda ayrışma ek kanıt oluşturuyor.

Çevrim kimliği yalnızca bölme ve geçmiş sıfırlama için kullanıldı. Normal test eşleri referans havuzunda yok. Her eğitim katında referans ve bozulma üretilen çevrimler ayrı. Tahmin girdilerinde gelecek satır, müdahale kanalı, pencere sınırı veya eşlenik farkı yok. Sınırlar yalnızca sentetik müdahale oluşturma ve puanlamada kullanıldı. Test sonuçları aday tasarımını etkiledi. Bu seçim yanlılığı nedeniyle bağımsız dış doğrulama gerekiyor.

## 3. Ana sonuçlar ve raylar

| Metrik | Standart | Optimize |
|---|---:|---:|
| Beş ana kat, F1 | %94,37 | %91,15 |
| Güç duyarlılığı | 427/508 | 403/447 |
| HR ve HL | 100/133 ve 22/34 | 38/68 ve 18/22 |
| Yanlış pozitif | 74/17975 | 88/15117 |
| Dosya sonu F1 | %91,51 | %93,98 |
| Dosya sonu güç | 257/319 | 180/218 |
| Dosya sonu yanlış pozitif | 24/4774 | 23/3840 |

Önceki ana katlarda yanlış pozitif sayıları 56 ve 81 idi. Ayrı normal dosyada 28 ve 38 olan yanlış pozitifler 72 ve 38 oldu. HR/HL güç yakalama sayıları değişmedi. Genel güç hedefi her tekil katta sağlanmıyor. Standart block3 örneğinde 23/34. Dört beş katlı dağılım ve üç sıralı blok her modda 23 sonuç verir. En yüksek FPR %0,9785. Aynı test çevrimleri farklı dağılımlarda tekrarlandığından 46 bağımsız gözlem yok.

[Katlar](stable/by_fold.csv) · [Toplamlar](stable/pooled.csv) · [Aday karşılaştırması](diagnostics/variants.csv) · [Hakem yanıtı](manuscript.md)

## 4. Tekrar üretim

Depo kökünden .venv-review ortamıyla çalıştırın. Mevcut sonuçların üzerine yazılmaz. İlk komut arşivdeki skorlarla tahmin ve bölme denetimlerini çalıştırır. Diğerleri yeni klasörlere rapor üretir.

```powershell
$py = '.\.venv-review\Scripts\python.exe'
& $py revision/sync/verify_sync.py
& $py revision/sync/stable.py revision/sync/new_evaluation
& $py revision/sync/holdout.py revision/sync/new_voltage
& $py revision/sync/compare_rf.py revision/sync/new_rf.csv
```

Sıfırdan eğitim için ayrı temiz çıktı yolları gereken sıra replay.py → states.py (final_tail için --tail, scores için bayraksız) → guarded.py → aligned.py (refresh_tail için --tail, refresh için bayraksız) → secondary.py → stable.py → holdout.py. Sabit girdi yolları nedeniyle bu sıra boş çıktı klasörleriyle ayrı çalışma kopyasında uygulanmalı. grid_fit ek deneyini quantized.py üretir. Ara adayların toplu özeti diagnostics/variants.csv içinde. Başarısız ve ara denemelerin ham çıktıları yerelde tutuldu.

[Ölçüm basamaklı ek eğitim](grid_fit/summary.csv) yalnızca dosya sonunda denendi. Bu ek modelle gerilim duyarlılığı tam eşzamanlı testte %75,94 ve %79,96, ölçüm basamaklarına uyan sürümde %45,89 ve %25,16. Son blok yanlış pozitif oranları %0,67 ve %0,60. Bu ek sonuçlar ana 46 değerlendirmeye dahil edilmedi. [Makale taslağı](manuscript.md) aynı ayrımlarda 150 ağaçlı Random Forest ile karşılaştırmayı da içerir. Bu çalışma Bayraktar ve Gökçen'in birebir tekrarı değildir.
