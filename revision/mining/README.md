# Maliyet duyarlı TCN ve GRU ile zor negatif eğitimi

Başlangıç dc047b2. Karar ve eğitim kuralları sınama puanlamasından önce 46565aa ile kaydedildi. Birincil aday calibrated, 46 kayıtlı ayrımın beşinde yanlış alarm sınırını aştı. Tüm hedefleri karşılayan aday çıkmadı. Önceden tanımlanan alternatiflerden strict yeni yük testinde %48,74 recall elde etti. Önceki çalışma ve canlı akış değiştirilmedi.

## 1. Eğitim kaybı ve zor negatifler

Her ayrımda TCN ve GRU için beş geçişli ortak başlangıç eğitimi yapıldı. Aynı başlangıç ağırlıkları, aynı normal ve sentetik örnekler, aynı ana minibatch sırası ve dört ek geçiş kullanıldı. Her model ayrı ayrı yalnız eğitim döngülerinden oluşturuldu. Eğitimde tekrarlanan pozitif ve negatifler testte yeniden örneklenmedi.

- plain standart ikili çapraz entropi ile regresyon kaybını kullanır.
- cost değişmemiş normal pencerelerde pozitif tahmine ayrıca 2,5 × softplus(logit − 0,7) × sigmoid(logit) maliyeti verir. Ceza yalnız temiz eğitim kopyalarında uygulanır.
- mine başlangıç ağının normal örneklerde iki sınıflandırma çıkışını 0,65 ve 0,35 ağırlıklarıyla birleştirir. Sürücü ve hareket hızı grubu başına sıfırdan yüksek puanlı örnekleri ve en yüksek yaklaşık %2'yi seçer. Aynı satırın ikinci kopyası havuza konmaz. Her ana minibatch için boyutunun yaklaşık 1/12'si kadar zor negatif tekrar gösterilir. Örnekler gerçek arıza etiketi içermez. Yüksek skor, nihai sistemin alarm verdiği anlamına gelmez.
- both aynı ceza ve örnekleme adımlarını birlikte uygular. Sonuçlar sabit eşikte karşılaştırıldı. Aynı güncelleme sayısında madencilik kolları daha fazla negatif örnek görür.

| Kural | Ana beş kat FP toplamı | Yeni gerilim recall | En yüksek FPR | Kayıtlı FPR ≥ %1 |
|---|---:|---:|---:|---:|
| plain | 264 | %62,08 | %1,892 | 12/46 |
| cost | 222 | %61,03 | %1,594 | 10/46 |
| mine | 232 | %61,50 | %2,218 | 12/46 |
| both | 222 | %61,21 | %1,533 | 11/46 |

İki yöntemin birlikte kullanımı ana toplamda 42 yanlış alarm satırını önledi (%15,91). Yalnız maliyet cezasına göre ek FP düşüşü olmadı. Madencilik tek başına toplamı azaltırken en kötü FPR'yi artırdı. both ile plain arasındaki gerilim farkı −0,87 yüzde puan. Eşlenmiş döngü bootstrap aralığı −1,42 ile −0,39 yüzde puan. Bu dört seçenek tek başına işletim koşullarını sağlayamadı.

## 2. Sürücü ve hız uzmanları

drive her sürücü için both ağırlıklarından başlayıp iki ek geçiş eğitir. speed optimize modda son konum adımı 110 kayıt biriminden büyük olan BHL pencerelerine üç ek geçiş uygular. Yüksek güç için kullanılan 1000 eşiği ayrı bir ölçüttür. Optimize BHL'nin tüm yüksek güç örneklerinde both %54,40, drive %56,32, speed %55,97 yakaladı. Kayıtlı sınır ihlalleri sırasıyla 11, 14 ve 17 ayrım. Hız uzmanı ayrı sürücü modelinin üzerine kalıcı bir avantaj göstermedi.

## 3. Birleşik kararlar

strict, maliyet, madencilik, ikisinin birleşimi ve uzman ağların puanlarını kullanır. Geçmiş dört güncellemeden sınırlı kanıt toplar. İki ağın desteğini, eski fiziksel uyumluluk modelini, güncelleme hızını ve temiz doğrulamadaki en yüksek puanı denetler. sustained alarmlarını korur. En uygun işletim noktası olduğu bağımsız veride doğrulanmadı.

| Yeni yüksek güç sınaması | sustained | strict | strict sayımı | strict %95 aralık |
|---|---:|---:|---:|---:|
| Standart BLO | %52,97 | %55,56 | 1349/2428 | %51,39–59,78 |
| Standart BHL | %47,81 | %48,60 | 923/1899 | %43,73–53,45 |
| Optimize BLO | %44,72 | %46,05 | 1072/2328 | %41,81–50,93 |
| Optimize BHL | %41,14 | %42,93 | 741/1726 | %36,94–48,83 |

Yeni seride 3945/8381 → 4085/8381. Kazanım +1,67 yüzde puan, eşlenmiş %95 aralık +0,98 ile +2,49. Tek kayıt birimlik sapmalar 1364/3494 → 1409/3494. Eşlenmiş temiz kontrolde 18/8381 aynı kaldı. Uygun 529 pencereden en az bir isabet görülenlerin sayısı 350'den 357'ye çıktı. Müdahaleden sonraki 12 satırda alarm 799/6480'den 802/6480'e çıktı. Eski çekilişte strict %48,76, sustained %47,69.

En hassas hybrid seçeneği aynı yeni seride %74,18 gördü. Standart BLO/BHL %79,53/%73,30 ve optimize BLO/BHL %69,07/%74,51. Kayıtlı 45 ayrımda sınır aşıldı, en yüksek FPR %5,90. Hybrid, önceki hassas alarmları ve gevşek sinir ağı kararını birleştirir. Bu sonucu yalnız eğitim değişikliğine mal etmemek gerekir.

## 4. Kayıtlı veride sınırlar

| strict | F1 | Güç recall | FPR | En yüksek FPR | Son blok güç |
|---|---:|---:|---:|---:|---:|
| Standart | %94,38 | 427/508 · %84,06 | 66/17975 · %0,367 | %0,878 | 257/319 · %80,56 |
| Optimize | %90,96 | 400/447 · %89,49 | 84/15117 · %0,556 | %0,847 | 180/218 · %82,57 |

Ana beş kat sayımları sustained ile aynı. Diğer ayrımlardan standard fresh3'te 3 ek yanlış alarm var. Ayrı temiz kontrolün en yüksek oranı %0,565. Güç isabetleri 46 ayrımda korundu. Her katın güç recall değeri %80 üstünde değil. Örneğin optimize group1 14/38. Son blok F1 %91,19 ve %94,22.

## Geçerlilik ve yeniden üretim

Eğitim, doğrulama ve test döngü kimlikleri her ayrımda ayrık. Zor negatif seçimi eğitimdeki temiz örneklerin kendi puanları ile sınırlı. Tahminde test etiketleri, müdahale zamanı, temiz eş veya gelecek sensör satırları kullanılmaz. Eğitimde örnek seçimi ile son değerlendirme ayrıdır. Doğrulama 41994, eski çekiliş 167029, yeni çekiliş 296131. Dört parçada parça indeksi tohuma eklenir. Döngü ve sürücü başına altı yüksek yük başlangıcı, 32 satır, eğitim P99−P1 farkının %3'ü ölçeğinde gürültü ve gerilim basamaklarına yuvarlama kullanılır. Her seri 540 müdahale içerir. Payda yalnız gerilimi gerçekten değişen ve gücü en az 1000 olan satırlardır. Dedektörün sistem alarmı ölçülür. Aynı penceredeki diğer satırlara isabet yayılmaz.

Son blokta 22 standart ve 23 optimize döngü önceki çalışmalarda da kullanıldı. Çekilişler bağımsız saha döngüleri sağlamaz. Program 5000 eşlenmiş döngü bootstrap tekrarı yapar. İki sürücü birlikte örneklenir. Alternatifler arasından seçim belirsizliği bu aralıklarda yer almaz.

Depo kökünden iki doğrulama komutu çalıştırılabilir.

```powershell
.\.venv-review\Scripts\python.exe revision/mining/check_mining.py --refit
.\.venv-review\Scripts\python.exe revision/mining/check_mining.py --replay
```

İlki son bloktaki ağları yeniden eğitir ve ağırlık, önek, tek döngü, yeni seri puanlarını kontrol eder. İkincisi kaydedilmiş puanlardan seçim, iki sınama ve denetim tablolarını yeni klasörde tekrar oluşturur ve birebir karşılaştırır. Tüm eğitimler için ayrı temiz kopyada draw_mining.py windows ve fit_all.py scores çalıştırılır. Mevcut dizinlerin üzerine yazılmaz. Önceki neural ve alt deneylerin çıktılarına ihtiyaç vardır. results/sources.csv birincil calibrated ile sensitive karşılaştırmasını verir. Tüm adaylar results/new/comparison.csv dosyasındadır.
