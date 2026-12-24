# EffiTrack | RTX 5070 deney sonuçları

**Karar.** Mevcut alarm sistemi korundu. Standart mod için uzun eğitimli ve sensör kısıtlı TabDDPM yeni çevrimlerde doğrulanmaya değer. Optimize modda aynı yöntem yanlış alarm hedefini kaçırdı. DGOT’un optimize moddaki küçük artışı için üstünlük kanıtı yetersiz. Sonuçları gördükten sonra iki mod için farklı yöntem seçmek keşifsel bir öneridir. Seçilmiş bir bileşimin bağımsız test başarısı olarak sunulmamalıdır.

## 1. Eğitim süresi

NVIDIA GeForce RTX 5070 Laptop GPU üzerinde iki üretici, iki bütçe ve on kat ile 40 eğitim tamamlandı. Kısa ve uzun koşular aynı CUDA ortamında çalıştı. Her üretim hem doğrudan hem de sensör blokları eşleştirilerek denendi. TabDDPM her iki sürede de eğitim verisinden öğrenilen kantil dönüşümünü kullandı.

| Üretici | Güncelleme | Standart F1 | Kısıtlı F1 | Optimize F1 | Kısıtlı F1 |
|---|---:|---:|---:|---:|---:|
| DGOT | 256 | %41,55 | %42,70 | %39,98 | %39,45 |
| DGOT | 1.280 | %41,88 | %41,62 | %40,44 | %39,59 |
| TabDDPM | 2.048 | %41,88 | %41,91 | %41,10 | %39,60 |
| TabDDPM | 4.096 | %41,86 | %41,78 | %40,72 | %39,81 |

Karşılaştırma için artırmasız F1 standartta %41,97 ve optimizede %39,78, SMOTE ile %41,01 ve %38,58 oldu. Üç ağaç modeli ve beş katın ortalaması kullanıldı. Uzun eğitim tek başına tutarlı bir artış sağlamadı. Kısıtlı uzun koşularda ortalama yanlış alarm oranı %53,50 ile %58,92 arasında kaldı. Bu sınıflandırıcılar tek başına alarm sistemi olarak uygun görünmüyor.

## 2. Sensör ilişkileri

Uzun eğitimde her bir sürücünün güç ve gerilim çiftleri ile konumları birlikte korundu. HR ve HL aynı donör satırdan alındı. Pozitif eğitimde görülmemiş çiftler DGOT’ta %91,89 ve TabDDPM’de %53,16 oranından sıfıra düştü. Korelasyon hatası sırasıyla 0,2763’ten 0,2421’e ve 0,2914’ten 0,1867’ye geriledi. Bunun maliyeti çeşitlilik oldu. Benzersiz satır oranı %48,26 ve %51,76’ya indi. Pozitif eğitimin birebir kopyaları %0,30 ve %5,51 oldu. Kısıtlar tüm makinenin fiziksel geçerliliğini kanıtlamaz.

## 3. Eski alarm sistemine ekleme

Aşağıda yalnızca aynı on group katında guard0.8 üzerine uzun ve kısıtlı üretimlerden öğrenilen ek kararın etkisi bulunuyor. F1 kat ortalaması, FPR en kötü kat ve güç recall toplam sayımlar üzerindendir. Ek TP ve FP ölçüm sayılarıdır.

| Mod | Etiket | Yöntem | F1 | En yüksek FPR | Güç recall | Ek TP / FP |
|---|---|---|---:|---:|---:|---:|
| Standart | Özgün | Eski | %92,79 | %0,466 | %83,27 | 0 / 0 |
| Standart | Özgün | DGOT | %92,73 | %0,943 | %83,27 | 16 / 23 |
| Standart | Özgün | TabDDPM | %93,07 | %0,466 | %83,27 | 30 / 8 |
| Standart | Kaydırılmış | Eski | %91,89 | %0,605 | %81,89 | 0 / 0 |
| Standart | Kaydırılmış | DGOT | %91,91 | **%1,026** | %81,89 | 19 / 20 |
| Standart | Kaydırılmış | TabDDPM | %92,26 | %0,605 | %81,89 | 34 / 4 |
| Optimize | Özgün | Eski | %89,44 | %0,597 | %87,89 | 0 / 0 |
| Optimize | Özgün | DGOT | %89,50 | %0,811 | %87,89 | 21 / 30 |
| Optimize | Özgün | TabDDPM | %89,27 | **%1,560** | %87,89 | 20 / 36 |
| Optimize | Kaydırılmış | Eski | %88,15 | %0,848 | %85,46 | 0 / 0 |
| Optimize | Kaydırılmış | DGOT | %88,31 | %0,978 | %85,46 | 24 / 27 |
| Optimize | Kaydırılmış | TabDDPM | %88,09 | **%1,628** | %85,46 | 23 / 33 |

## 4. İstatistik ve sınırlamalar

Standart TabDDPM için eski sisteme göre birleştirilmiş F1 değişimi özgün etikette +0,230 puan (%95 aralık −0,002 ile +0,558), kaydırılmış etikette +0,306 puandır (+0,014 ile +0,724). Optimize DGOT’un iki aralığı da sıfırı içerdi. Birleştirilmiş F1 ile kat ortalaması farklıdır. İki ölçü küçük farklarda ters yön gösterebilir. CPU tekrarı da aynı büyüklükte kazanım göstermedi. Analiz tek tohum düzenine ve önceden incelenen çevrimlere dayanır. Tüm eski ayrımlara genellenemez.

[Protokol ve tekrar](METHODS.md) · [Makaleye ek](manuscript.md) · [GPU model sonuçları](cuda/report/means.csv) · [Kalite](cuda/report/quality.csv) · [Katlar](cuda/report/cascade.csv) · [Alarm özeti](cuda/report/cascade_means.csv) · [Alarm farkları](cuda/report/cascade_bootstrap.csv) · [Sınıflandırıcı farkları](cuda/report/bootstrap.csv) · [CPU kontrolü](cpu/report/cascade_means.csv)
