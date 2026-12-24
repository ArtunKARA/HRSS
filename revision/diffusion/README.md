# EffiTrack | Checklist 4.4 ek deneyi

## Hocaya kısa yanıt

Hocam, gönderdiğiniz DGOT ile birlikte TabDDPM ve Diffusion-TS’yi iki çalışma modunda SMOTE ve artırmasız eğitimle karşılaştırdım. Çevrimleri ayırdım ve sentetik veriyi yalnızca eğitim bölümünden ürettim. DGOT, üç ağaç modelinin ortalamasında SMOTE’u standart modda 0,30 ve optimize modda 1,13 F1 puanı geçti. İki modda da artırmasız eğitimin altında kaldı. Optimize modda en iyi ortalamayı daha uzun eğitilen, dağılım dönüşümlü TabDDPM verdi. Yanlış alarm oranları yüksek olduğu için sonuçları makalede ayrı bir veri artırma deneyi olarak sunmayı öneriyorum.

## 1. Hangi yöntemler denendi?

[sources.py](sources.py) kaynak sürümlerini sabitler. Yazarların model bileşenlerini HRSS’ye uyarladık. İşlemci üzerinde sınırlı eğitim bütçesi kullandık. Özgün yayın sonuçlarının tekrarı iddiası yoktur.

- [DGOT](dgot.py) için U-Net, ayırt edici ağ ve dört adımlı koşullu üretim kullanıldı. Eğitim döngüsü ve CPU örneklemesi yerel olarak uyarlandı.
- [TabDDPM](tabular.py) için üç adet 256 birimli katman ve 64 difüzyon adımı kullanıldı. İlk koşuda üretim değerlerinin %50,17’si eğitim aralığının dışına çıktığı için [ek koşuda](quantile.py) eğitim dağılımını kantillerle normale dönüştürdük ve 256 yerine 2048 güncelleme yaptık. İki değişikliğin katkısı ayrı ölçülmedi.
- [Diffusion-TS](sequence.py) için tek kodlayıcı ve çözücü katmanı, dört başlık, 64 difüzyon ve 16 örnekleme adımı kullanıldı. Her eğitim penceresi aynı çevrimde art arda gelen 16 pozitif ölçüm içerdiği için kısa anomaliler üreticiye doğrudan örnek olamadı.
- Ana koşular 256 güncelleme ve 64 örneklik gruplarla yürütüldü. Aynı güncelleme sayısı eşit işlem maliyeti anlamına gelmez.

## 2. Sızıntı kontrolleri

İki orijinal anomali dosyasını ayrı değerlendirdik. Zaman damgasının sıfırlanmasıyla bulunan 106 standart ve 111 optimize çevrimi beş gruba ayırdık. Her turda üç grup eğitim, bir grup doğrulama, bir grup test için kullanıldı. [Kontrol kodu](verify.py) arşivdeki indekslerle eşleşmeyi, çevrim ayrılığını, pencere sürekliliğini, eğitim sınırlarını, kayıtlı tahminleri ve sonuçların tekrar hesaplanmasını denetler. [Bölüm kayıtlarında](quality/splits.csv) dosya özetleri ve örnek sayıları bulunur.

Orijinal etiketler korundu. Sınıflandırıcı girişleri tam sayıya yuvarlanan 18 kanaldan oluştu. Zaman damgası ve etiket girişe eklenmedi. Ölçekler, komşular ve üreticiler yalnızca eğitimden öğrenildi. Sentetik değerler eğitim aralığıyla sınırlandı ve yuvarlandı. Test veya doğrulamaya sentetik satır eklenmedi. Çevrim ayrımı aynı örüntünün başka çevrimde tekrarlanmasını engellemez. Daha önce çalışılan veri üzerindeki bu pilot bağımsız dış doğrulama sağlamaz.

## 3. Başarı ve yanlış alarmlar

Her hücre RF, XGBoost ve LightGBM için beşer katın eşit ağırlıklı ortalamasıdır. Değerler yüzde cinsindendir. Eşik her koşuda doğrulama F1’i ile seçildi. Her tablosal artırma yöntemi için 10 kat toplamında 68.715 pozitif satır eklendi. Katlar arasında eğitim verisi tekrar kullanılır.

|Yöntem|Standart F1|Optimize F1|Standart FPR|Optimize FPR|
|---|---:|---:|---:|---:|
|Artırmasız|41,97|39,78|58,54|55,79|
|Azaltma|40,77|40,09|65,79|58,35|
|Tekrarlama|41,49|39,81|64,85|60,50|
|Pozitif blok|41,56|39,40|61,71|58,40|
|SMOTE|41,01|38,58|59,33|56,49|
|DGOT|41,31|39,71|58,65|56,86|
|TabDDPM|41,67|39,64|53,80|56,12|
|Diffusion-TS satırları|41,64|38,66|57,91|56,62|
|TabDDPM ek koşu|42,11|41,16|54,23|53,97|

Tablosal modellerde zaman bağlamı yoktur. Önceki çok aşamalı sistemin F1’i ile doğrudan kıyaslanamaz. 270 tablosal eğitime ek olarak 40 LSTM eğitimi yaptık. LSTM’de her pozitif pencere tek hedef taşıdı. Pencere sayısı artırma kollarında eşitlendi. SMOTE beş komşuyla tüm pencereye uygulandı. DGOT ve TabDDPM satırlarına yapay sıra verilmedi.

|LSTM ortalama F1 (%)|Standart|Optimize|
|---|---:|---:|
|Artırmasız|43,82|36,25|
|Tekrarlama|41,75|37,28|
|Pencere SMOTE|43,90|34,24|
|Diffusion-TS|43,66|36,93|

[Katlar](results/folds.csv) ve [ortalamalar](results/means.csv) AP, AUC, precision ve recall içerir. [Eşleştirilmiş bootstrap](results/bootstrap.csv) 5.000 tekrar ile çevrimleri yeniden örnekler ve birleştirilmiş F1 farkını ölçer. Bu değer kat ortalamasından farklıdır. DGOT için altı karşılaştırmanın tamamında %95 aralık sıfırı içerdi. Optimize LightGBM’de ek TabDDPM koşusunun SMOTE’a farkı +3,16 puan ve aralık +0,94 ile +5,56 puandır. Çoklu karşılaştırma düzeltmesi yapılmadı. Tek eğitim tohumu düzeniyle elde edilen aralıklar yeniden eğitim değişkenliğini kapsamaz.

[Ek eşik testi](results/budget.csv) kayıtlı skorları kullandı. Doğrulama negatiflerinde %1’den az alarm üretecek sıra istatistiği seçildi. Eşit skorlar dışarıda bırakıldı. 310 testin 195’i sınırı korudu. Optimize modda beş katın tamamında geçen kombinasyon yoktu. Standartta geçen beş kombinasyonun en yüksek ortalama genel recall değeri %2,01 oldu. Güç alt türü ve kaydırılmış etiketler bu deneyin kapsamı dışındadır.

## 4. Üretilen veriye güvenebilir miyiz?

[Kalite ölçümleri](quality/means.csv) on katın ortalamasıdır. SMOTE satırlarının %52,53’ü yuvarlamadan sonra eğitimde birebir vardı. Üç üreticide birebir satır eşleşmesi görülmedi. Bu sonuç ezberlemeyi dışlamaz. Aynı sürücüde eğitimde gözlenmeyen güç-gerilim çiftlerinin oranı SMOTE’ta %25,50, DGOT’ta %93,99, TabDDPM’de %77,81, ek koşuda %55,15 ve Diffusion-TS’de %85,50 oldu. Bu çiftlerin fiziksel olarak olanaksız olduğu doğrulanmadı.

[Zaman kontrolünde](quality/temporal.csv) gerçek pozitif eğitim pencerelerinde ardışık adımların %69,80’inde 18 kanalın tamamı sabitti. Diffusion-TS’de oran sıfırdı. Sonraki deneyde sabit kalma sürelerinin ve sürücü çiftlerinin eğitim içi kalite ölçütü olarak kullanılmasını öneriyoruz. Yeni seçimlerin bağımsız çevrimlerde doğrulanması gerekir.

## Tekrar çalıştırma

HRSS kökünde mevcut sonuçları doğrulamak için aşağıdaki komutu kullanın.

    .\.venv-review\Scripts\python.exe revision/diffusion/verify.py

Sıfırdan eğitim için ayrı çalışma kopyasında yalnızca kod ve belgelerle başlayın. Data altındaki iki orijinal anomali CSV’si, revision/experiment.py, revision/temporal.py ve revision/checklist/benchmark altındaki on indeks arşivi gereklidir. Çıktı klasörleri mevcutsa üretim durur. ZIP, üçüncü taraf depolarını ve HRSS girdilerini içermez. Eğitim ağırlıkları saklanmadı. Üretilen örnekler, kayıplar ve sınıflandırıcı skorları saklandı.

Python 3.12.14, CPU PyTorch 2.16.0, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.10.0, XGBoost 3.4.1 ve LightGBM 4.7.0 kullanıldı. Aynı ortamda HRSS kökünden sırasıyla çalıştırın.

    python revision/diffusion/sources.py
    python revision/diffusion/dgot.py
    python revision/diffusion/tabular.py
    python revision/diffusion/quantile.py
    python revision/diffusion/sequence.py
    python revision/diffusion/compare.py tables
    python revision/diffusion/compare.py sequence
    python revision/diffusion/quality.py
    python revision/diffusion/measure.py
    python revision/diffusion/verify.py
