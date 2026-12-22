# Bir ölçümlük etiket kaymasına duyarlılık

007720d tabanında yalnız yeni klasörde çalışıldı. Eğitim dosyaları ve yayımlanmış etiketler değiştirilmedi. Önceki [kaynak incelemesi](../evidence/README.md) etiketlerin normal karşılıkla önceki ölçümdeki farkla uyumlu olduğunu gösterdi. Bu gözlem bir hata veya kasıt kanıtı değildir. Ana sonuçlar özgün etiketlerle kalmalı.

## Protokol

Aynı x[t] için özgün y[t] ve bir ölçüm erkene alınan y[t+1] karşılaştırıldı. İkinci tanım yalnız çevrim içindeki hedef dizisine uygulanır. Özellikler ve tahminler kaydırılmadı. Sabit bir saniye farkı varsayılmadı. İlk satır korundu. Sonraki etiketi bilinmeyen son satır iki koldan da çıkarıldı. Eğitim, doğrulama ve testte aynı çevrimden başka bir kümeye geçilmedi. Normal eş dosyalardan etiket tamamlanmadı. Etiket farkı veya gelecek ölçüm model girdisi olmadı.

[Karşılaştırma desteği](results/support.csv) standart 23.539, optimize 19.523 satır. 217 çevrim sonu hariç 43.062 satırın 341'inde hedef değişti. Önceki 342 sayısı doğrudan normal farkıyla tam dosya kıyasına aittir. Bu deneyde iki kolda son satırlar hariç tutuldu. Bu nedenle başlangıç metrikleri önceki tam dosya tablolarından az da olsa farklıdır.

## Sabit tahminler

[Temel modeller](results/fixed_delta.csv) 26 yapılandırmada, iki modda beşer kat. Arşiv skorları kullanıldı, eşikler özgün doğrulama etiketlerinden yeniden hesaplanıp arşivle eşleştirildi. Her iki modda tüm yapılandırmaların beş kat ortalama F1 farkı pozitif. Ortanca artış standartta 0,23 ve optimized modda 0,30 yüzde puan. Bu ayrı modeller üzerinde test sonrası seçim yapılmadı.

[high sistemi](results/folds.csv) yeniden eğitilmedi. Dondurulmuş kuralların 46 ayrımındaki TP, FP ve sınıf sayıları önce tam dosyalarda doğrulandı. Aşağıdaki ana grup sayıları beş katın TP, FP, FN değerleri toplanarak hesaplandı. Son blok dosya sırasındadır.

| Ölçüm | Standart özgün | Standart erken | Optimize özgün | Optimize erken |
|---|---:|---:|---:|---:|
| Ana F1 | %94,40 | %93,34 | %90,76 | %89,12 |
| Son blok F1 | %91,88 | %89,56 | %94,30 | %91,02 |
| Güç çevrimlerinde recall | 437/508 | 427/508 | 399/446 | 387/447 |
| Ana yanlış pozitif | 74 | 107 | 95 | 141 |

Birleştirilmiş ana F1 farkı standartta −1,05 puan (%95 aralık −1,37 ile −0,82), optimized modda −1,63 puan (−2,12 ile −1,29). Ayrımların en yüksek etiketli FPR değeri %0,984’ten %1,314’e çıktı. Özgün 0/46 iken erken 8/46 ihlal. Sekizi de optimized modda. En yüksek değer fresh2. Yeni yanlış pozitifler alarm sayısındaki artışı göstermez. Aynı kararlar farklı zamanlarda pozitif kabul edilir. Temiz kontrol sinyalleri ve sentetik gerilim çekilişleri bu deneyde değişmedi. Bu kıyas %74,18 stres testi hedefini yeniden ölçmez.

[Başlangıç analizi](boundaries.csv) ana gruplarda 221 yeni başlangıcın 21'inde alarm var. Bir sonraki ölçümde 92'sinde alarm var. Pozitiften negatife dönen 120 bitiş satırında 100 alarm var. Bu nedenle TP sayısı 79 azalıyor. Etiket ve sistem yanıtı arasındaki ilişki gözlemseldir. Donanım gecikmesi çıkarılamaz.

## Kontrollü yeniden eğitim

RF, LightGBM ve LSTM için aynı indislerde 60 eğitim yapıldı. İki eğitim kolunda da çevrimlerin son satırı çıkarıldı. 42 tohumu ve önceki ayarlar kullanıldı. Her aşamada doğrulama F1'iyle tek eşik seçildi. original özgün eğitim, doğrulama ve sınama. rescore yalnız sınama hedefini değiştirir. recalibrate doğrulama hedefini de değiştirir. retrain tüm kümelerde erken hedefi kullanır. fixed0 ve fixed1 ise tam eğitim verisiyle arşivlenen puanların ortak satırlarda kıyaslanmasıdır.

| Model | Standart F1 özgün → erken | Optimize F1 özgün → erken |
|---|---:|---:|
| RF | %42,84 → %42,76 | %42,37 → %41,40 |
| LightGBM | %41,11 → %41,83 | %39,99 → %40,00 |
| LSTM | %44,33 → %43,78 | %35,61 → %37,89 |

[Çevrim bazlı eşlenmiş bootstrap](results/bootstrap.csv) her modda 5000 tekrar kullanır. Altı yeniden eğitim farkının da %95 aralığı sıfırı içerir. Aralıklar sabit eğitimlere koşulludur. Tohum ve model seçimi belirsizliği dahil değildir. Önceki çalışmalarda aynı çevrimler görüldüğünden dış doğrulama iddiası yoktur. [Kat ortalamaları](results/means.csv) birleştirilmiş ölçümlerden farklı olabilir.

## Tekrar üretim

Proje kökünde .venv-review ve önceki checklist/sequential önbellekleriyle yeni çıktı dizinlerinde sırasıyla refit.py, high.py, measure.py ve verify.py çalıştırılır. Çıktı varsa üzerine yazılmaz. verify.py tabloları geçici dizinde baştan hesaplar ve birebir karşılaştırır.
