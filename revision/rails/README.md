# HRSS | Ray modelleri ve düşük yanlış alarm hedefi

**Sonuç.** Beş ayrık çevrim katında birleştirilmiş yanlış pozitif oranı iki modda da %1'in altına indi. İki sentetik deney grubunda da toplam duyarlılık %70'i geçti. Buna karşılık önceki modele göre tüm anomali türlerini kapsayan F1 düştü. Bu sürümü düşük yanlış alarm hedefli bir deney olarak raporlayın. Sahada önceki modeli değiştirmek için kanıt yetersiz.

[Makale tablosu](locked/summary.csv) · [Katlar](verified/folds.csv) · [Güven aralıkları](verified/intervals.csv) · [Çevrimler](verified/runs.csv) · [Stres testleri](verified/stress.csv) · [Vektörel grafik](verified/rails.pdf) · [Hakem yanıtı](response.md)

![Raylar ve yanlış alarm](verified/rails.png)

A paneli kayıtlı veride aynı uzunlukta yalnız güç kanalı farklı olan çevrimlerin pozitif satırlarını gösterir. B paneli doğrudan değiştirilen rayın kendi alarmını ölçer. I aynı pencerelerin tekrarını, II yeni süre ve çarpanları ifade eder. C panelinde her modun altındaki Clean ayrı normal dosyadır.

## 1. Makaleye aktarılabilecek ana tablo

Tüm oranlar kat sayımlarının birleştirilmesiyle hesaplandı. Önceki sonuçlar 61bfc4c sürümündeki selected politikasıdır. Duyarlılık TP/(TP+FN), yanlış pozitif oranı FP/(FP+TN). Birbirini izleyen uyarılar ayrı satır olarak sayıldı. Bunlar operatör bildirimi sayıları değildir.

| Ölçüt | Standart önceki → yeni | Optimize önceki → yeni |
|---|---:|---:|
| HR | 57 → 90 / 133 | 30 → 37 / 68 |
| HL | 6 → 20 / 34 | 16 → 17 / 22 |
| İki ray birlikte | %37,72 → %65,87 | %51,11 → %60,00 |
| Altı cihazda güç duyarlılığı | %72,05 → %82,09 | %84,79 → %90,38 |
| Yanlış pozitif / negatif | 407 → 163 / 17.975 | 245 → 121 / 15.117 |
| Yanlış pozitif oranı | %2,26 → %0,91 | %1,62 → %0,80 |
| Normal dosyada yanlış pozitif | 268 → 84 / 25.907 | 103 → 54 / 21.329 |
| En az bir yanlış alarm görülen normal çevrim | 36 → 14 / 106 | 34 → 15 / 111 |
| Tüm satırlarda F1 | 0,856 → 0,842 | 0,844 → 0,754 |

HR ve HL toplamında yalnızca 7 ve 5 çevrim bulunuyor. Sabit tahminlerle 5.000 çevrim bootstrap tekrarında %95 duyarlılık aralıkları raylarda %25,5–82,5 ve %26,9–82,6, tüm güç çevrimlerinde %70,2–89,7 ve %78,5–97,6. Bu aralıklar model seçimi ve yeniden eğitim belirsizliğini içermez. Standart HR 100 ve 101 numaralı çevrimlerde isabet yok. Optimize HR 104'te yalnızca 2/20. Güncel veriler bütün raylarda %70 gerçek kayıt duyarlılığını desteklemiyor.

## 2. Sıralı stres kontrolü

| Ardışık test bloğu | Standart yanlış pozitif | Optimize yanlış pozitif | Standart / optimize güç duyarlılığı |
|---|---:|---:|---:|
| İlk | %0,39 | %0,95 | Pozitif güç alt grubu yok |
| Orta | %1,10 | %0,90 | %50,00 / %81,82 |
| Son | %0,78 | %0,73 | %79,00 / %80,73 |

Son blokta HR isabeti 32/75 ve 27/61. HL örneği yok. Beş grup katının standart 1 numaralı katında etiketli dosyanın negatiflerinde %1,96, ayrı normal kayıtlarda %1,05 yanlış pozitif gözlendi. Dolayısıyla %1 sınırı her ayrımda sağlanmıyor. Dosya sırası doğrulanmış takvim zamanı değildir.

## 3. Eşleştirilmiş sentetik deneyler

| Değiştirilen satırlarda isabet | Standart | Optimize |
|---|---:|---:|
| Önceki yöntem, deney I | 33.555 / 56.448 | 34.952 / 53.568 |
| Yeni yöntem, deney I | 41.187 / 56.448 (%72,96) | 38.653 / 53.568 (%72,16) |
| Yeni yöntem, deney II | 41.047 / 52.344 (%78,42) | 41.285 / 55.008 (%75,05) |
| Yalnız HR / HL, deney I | %79,74 / %82,66 | %79,81 / %73,25 |
| Yalnız HR / HL, deney II | %81,78 / %84,61 | %71,01 / %73,54 |

Deney I önceki 742 pencere, 8/24/48 örnek, 0,60/0,75/0,85/1/1,15/1,25/1,40 katsayılarıyla 5.194 koşul içerir. Deney II sabitlenen kuralın ardından 797 pencere, 12/20/36 örnek, 0,65/0,78/0,88/1/1,12/1,22/1,35 katsayılarıyla 5.579 koşul içerir. Her iki deney de aynı son bloktaki normal çevrimleri kullanır. Bunlar 10.773 bağımsız olay değildir. İkinci deney yeni bir saha serisi değildir.

Simülatör yalnız etkin güç pencerelerini seçer. Her çarpan için aynı başlangıç ve süre kullanılır. Algılayıcıya başlangıç, süre ve çarpan verilmez. Enjeksiyon noktasından itibaren yalnız ilgili cihazın eşik üstü satırları sayılır. 1,00 kontrolü duyarlılık paydasına dahil değildir. Kontrolde I için 7/9.408 ve 0/8.928, II için 0/8.724 ve 0/9.168 yanlış isabet var. Deney I tek çarpan bazında en düşük duyarlılık %65,72 ve %66,83. Deney II altı çarpanın her birinde mod toplamında %70 geçildi. Yuvarlanmış sinyallerdeki bu değişiklikler fiziksel arıza kanıtı değildir.

## 4. Yöntem ve sızıntı denetimi

- Zaman sıfırlaması çevrim sınırını belirler. Önceki katlar ve üç ileri blok korundu. Eğitim grupları ölçüm değerleri referansı ve uzman eğitimi için iki ayrık parçaya bölündü. Eğitim verisi normal dosyalardan gelir. Test grubunun normal karşılığı eğitime veya eşik kalibrasyonuna girmez. Test ikizleriyle kanal grubu tayini sonradan yapılır.
- İki LightGBM uzmanı eğitildi. Biri dört bant, diğeri iki ray içindir. Ray uzmanı eş rayın konumunu, gücünü, gerilimini ve iki ray arasındaki farkları kullanır. Geçmiş iki farklı cihaz durumu izlenir. Sayısal ölçüm uyumu, eğitimde gözlenen güç değerlerine uzaklık, olası gerilim sapması ve geçmişte kullanılan 32.768 adımlı kodlama varsayımından yararlanır. Bu fiziksel bir kalibrasyon değildir. Girdi biçimi değiştiğinde taşınabilirlik açık bir sorudur.
- Eğitimde bir defada tek cihaz bozulur. ±%8–48 rastgele çarpan veya toplamsal sapma uygulanır. Etiketli dosyanın son blok oranı kural olarak kullanılmaz. Girdiler yuvarlanır. Her çevrim başında geçmiş sıfırlanır. Tekrar eden ölçümler için son değişim esas alınır.
- Bir cihazın uzman skoru p için e = −ln(max(1−p, 10⁻⁸)). Alarm kanıtı 0,60 e(t) + 0,25 e(t−1) + 0,15 e(t−2) + 0,20 min(e(t), önceki beş e değerinin en büyüğü). Eşik, doğrulamadaki negatiflerin ve ayrı normal doğrulama satırlarının cihazlar arası maksimum skorunun %99,2 dilimleri ile −ln(0,04) alt sınırının en büyüğüdür. Önceki genel modelin skoru ≥0,99 olduğunda da alarm üretilir. Sentetik deneyler yalnız değiştirilen cihaz kolunu ölçer.
- Önceki [aday kurallar](policies/summary.csv) ve [ardışık kurallar](gated/summary.csv) araştırma sırasında değerlendirildi. Birleştirme kuralı ve ek stres koşulları badb41e sürümünde kaydedildi. İlk stres seti ile önceki test sonuçları tasarımı etkiledi. Kuralın veri akışında test sızıntısı saptanmadı, fakat araştırma tekrarları nedeniyle performans tahmini iyimser olabilir.
- Ayrı doğrulama kodu 16 ayrımda indeksleri ve normal referans örtüşmesini, eşikleri, sınırlı geçmiş hesabını, karışıklık matrislerini ve satır toplamlarını tekrar hesapladı. İlk 48 satır ile tam çevrimin başlangıç tahminleri karşılaştırıldı. Güç isabetlerinin tamamında ilgili cihaz modelinin kendisi alarm verdi. Bu yazılım denetimidir. Bağımsız insan hakem veya bağımsız saha doğrulaması yapılmadı.

## 5. Tekrar

Depo kökünde önceki Python ortamı ve revision/regression arşivleri gerekir. Aşağıdaki komutlar yeni klasöre yazar. Sadece denetim için verify_rails.py ilk argüman olarak revision/rails ile, ikinci argüman olarak yeni bir klasörle çalışır.

~~~powershell
New-Item -ItemType Directory repeat_rails
python revision/rails/rail.py repeat_rails/ordered block
python revision/rails/rail.py repeat_rails/group group
python revision/rails/policy.py repeat_rails repeat_rails/policies
python revision/rails/measure.py repeat_rails policies
python revision/rails/matched_rails.py repeat_rails repeat_rails/matched.csv
python revision/rails/gated.py repeat_rails repeat_rails/gated
python revision/rails/matched_rails.py repeat_rails repeat_rails/gated/matched.csv --gated
python revision/rails/locked.py repeat_rails repeat_rails/locked
python revision/rails/challenge.py repeat_rails
python revision/rails/verify_rails.py repeat_rails repeat_rails/verified
python revision/rails/figure_rails.py repeat_rails
~~~
