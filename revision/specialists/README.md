# HRSS | Etiket kökeni ve güç anomalileri

**Ana bulgu.** Normal dosyanın aynı sıradaki çevrimiyle bir önceki sensör satırını karşılaştırınca 43.279 etiketin tamamı yeniden elde edildi. Bu, mevcut dosyaların yapısına ilişkin bir gözlemdir. Orijinal üretim betiği, yöntem sırası, kaymanın kasıtlı olup olmadığı ve etiketleri onaylayan kişi doğrulanmadı. Bu eşleştirme yalnızca geriye dönük inceleme ve alt grup değerlendirmesi içindir.

[İngilizce hakem yanıtı](response.md) · [Çevrim bazlı veri incelemesi](provenance.csv) · [Tam ondalık denetimi](label_check.csv) · [Modeller](report/summary.csv) · [Genişletilmiş uzman](extended/scores.csv) · [Alarm bütçesi](calibration/budget.csv)

## 1. Anomaliler nasıl üretildi?

- [inIT veri kartı](https://www.kaggle.com/datasets/init-owl/high-storage-system-data-for-energy-optimization) iki çalışma modu, normal ve anomalili kayıtlar ile satır etiketlerini tanımlar. Karttan gerçek saha arızası oranı, enjeksiyon operatörü, şiddet veya doğrulayıcı çıkarmak mümkün değil.
- [von Birgelen ve Niggemann, ETFA 2017, §IV.B, s. 6](https://zenodo.org/records/1409666/files/SOM_HybridAutomata_PdfExpressSigned.pdf#page=6) ve [IMPROVE kitap bölümü, §4.2, s. 49](https://dlib.hust.edu.vn/bitstream/HUST/25733/1/OER000004532.pdf#page=55) HRSS eğitim çevrimlerini değiştirerek yapay anomali oluşturulduğunu bildiriyor. Bir veya birkaç sinyal artırılıyor ya da azaltılıyor, çevrimler kısaltılıyor veya sabit diziler ekleniyor. Yazarlar bazı değişimlerin normal dağılım içinde kalabildiğini de belirtiyor. Yayınlardaki 107 eğitim, 113 değerlendirme çevrimi ve 7.365 pozitif gözlem burada birebir tekrarlanmıyor. Aynı sürüm iddiası kurmayın.
- Bu çalışmalardaki %60, NNPCA algılama eşiğidir. [Bayraktar ve Gökçen, s. 94](https://dergipark.org.tr/tr/download/article-file/1273723) atfını etiket üretim kuralı olarak aktarmak için yeterli dayanak yok. [Kadomskyi](https://ceur-ws.org/Vol-2845/Paper_2.pdf) genlik ve zamanlama ayrımını destekliyor. Depodaki AnomalyDetection.scala farklı dosyalara yazıyor. Kaynak taramasında yayımlanmış orijinal enjeksiyon kodunu doğrulayamadık.

### Yerel yeniden yapılandırma

Her dosyada Timestamp geriye gidince yeni çevrim başlıyor. Sıra numarası eşit çevrimler eşlendi. İlk satırın etiketi sıfır. Sonraki her t için gözlenen kural, t−1 satırı normal kayıtta yoksa veya 18 sensörden herhangi biri o sırada farklıysa 1, aksi halde 0. Zaman damgası karşılaştırması gerekmiyor. İkinci okuyucu CSV metnini Decimal ile doğrudan karşılaştırdı. Test etiketlerinde kaydırma veya düzeltme yapılmadı.

| Mod | Satır | Pozitif | Aynı satırda zaman veya sensör karşılaştırmasıyla uyuşmazlık | Önceki satırda yalnız sensörlerle uyuşmazlık |
|---|---:|---:|---:|---:|
| Standart | 23.645 | 5.670 | 162 | 0 |
| Optimize | 19.634 | 4.517 | 180 | 0 |

| Normal karşılığa göre sınıf | Standart çevrim | Optimize çevrim |
|---|---:|---:|
| Daha kısa | 33 | 32 |
| Daha uzun | 15 | 15 |
| Eşit uzunluk, yalnız güç farklı | 16 | 16 |
| Yalnız konum farklı | 12 | 12 |
| Yalnız gerilim farklı | 6 | 4 |
| Birkaç kanal farklı | 22 | 29 |
| Özdeş sensörler ve eşit uzunluk | 2 | 3 |

Sinyal dizileri üzerinden 15 ve 16 kısaltma tek bir bitişik silmeyle, 14 ve 14 uzatma tek bir sabit bloğun eklenmesiyle tam açıklanıyor. Diğerlerini zorla sınıflandırmadık. Bunlar benzersiz üretim açıklaması veya bağımsız fiziksel olay sayısı değildir.

Yalnız güç farklı olan standart 16 çevrimde 3 sabit ekleme, 11 çarpan, 2 diğer örüntü var. Optimize modda 6 sabit ekleme, 9 çarpan ve 1 diğer örüntü var. Her iki modda da son bloktaki çarpanlar 0,70 iken ilk bölümlerde 1,20 ve 1,30 örnekleri var. Negatif güç ve olağandışı büyüklükler bazı çevrimlerde görülüyor. Cihaz birimleri ve işaret kuralları bilinmediği için fiziksel imkânsızlık veya belirli bir gürültü dağılımı atamadık.

## 2. Tahmin yöntemi ve sızıntı önlemleri

Önceki LightGBM ve sabit zaman profilli CatBoost skorları donduruldu. Eğitim, doğrulama ve test indisleri önceki NPZ kayıtlarıyla eşleştirildi. Eğitimdeki normal çevrimlerin sensör vektörleri doğrulama ve testte birebir görülmüyor. Test ikizleri, özgün kesir bayrağı, çevrim sonu, grup kimliği ve gerçek anomali tipi modele verilmedi. Pencereler çevrim başında sıfırlanır. Alt grup seçimi tahminler üretildikten sonra yapılır.

Güç, konum ve gerilim için ayrı LightGBM modelleri altı tahrik biriminin ölçümlerini ortak öğrenir. Normal eğitim çevrimlerinde aktif ölçüm çevresindeki 10–65 örneklik hedef aralıklara iki rastgele kazanç ve bir toplamsal sapma denemesi uygulanır. Büyüklük %10–45 aralığında, yön iki taraflıdır. Toplamsal sapmanın ölçeği ilgili eğitim sinyalinin mutlak değerinin %90 dilimidir. Orijinal ve değiştirilmiş gözlemler eşleştirilir. Gerçek test genliği sabitlenmedi. Bu değişiklikler sensör stres testidir, fiziksel arıza simülasyonu olarak doğrulanmadı.

Anlık sinyaller, geçmiş farklar, son 5 ve 16 ölçüm özetleri ve güç/gerilim ilişkisi kullanıldı. Genişletilmiş uzman yuvarlanmış değerlerde 32.768 adımlı bir sayısal kodlama varsayımıyla bölüm artıklarını da dener. Bunun PLC'de kullanılan kodlama olduğu bilinmiyor. Bu özellik farklı kayıt biçimlerine taşınmayabilir. Bu nedenle sade model ve tam sayı kalıntıları çıkarılan kontrol de raporlandı.

## 3. Son blok sonuçları

Güç alt grubu, eşit uzunlukta yalnız güç sütunu değişen 10 standart ve 7 optimize çevrimden oluşuyor. Payda bu çevrimlerdeki **etiketli satırlar**. Genel F1 ve yanlış alarm sayısı tüm son bloğu kapsıyor. Sağdaki iki sayı her zaman standart / optimize sırasındadır.

| Politika | Genel F1 | Güçte yakalanan / 319 ve / 218 | Tüm yanlış pozitifler |
|---|---|---|---|
| Önceki LightGBM | 0,441 / 0,473 | 43 / 16 | 146 / 85 |
| Ek tam sayı özellikleri çıkarılmış uzmanla birleşim | 0,624 / 0,541 | 154 / 30 | 183 / 89 |
| Sade güç uzmanı, sabit 0,95 | 0,661 / 0,582 | 191 / 46 | 174 / 106 |
| Sade güç uzmanı, cihaz başına uyarlamalı | 0,654 / 0,627 | 192 / 77 | 214 / 169 |
| Tüm uzmanlar ve zaman modeli | 0,673 / 0,569 | 204 / 111 | 345 / 520 |
| Genişletilmiş güç uzmanı, sabit 0,95 | 0,629 / 0,636 | 194 / 95 | 206 / 112 |
| Genişletilmiş güç uzmanı, cihaz başına uyarlamalı | 0,599 / 0,623 | 168 / 104 | 207 / 190 |

Birleşim, ana model veya uzman eşik aşımıdır. Ana modelin eşiği doğrulama F1'inden, uyarlamalı cihaz eşikleri doğrulamadaki negatiflerin %99,8 diliminden alınır. Eşikler çalışırken yeniden öğrenilmez. Bir önceki uzman skorunu kullanmak sade birleşimin F1'ini 0,657 / 0,579 yaptı. Etiket farkını açıklayan kayma tek başına performans artışı sağlamıyor. Tüm uzmanların alarmını doğrudan birleştirmek aşırı yanlış alarm üretiyor.

Genişletilmiş sabit modelin yalnız güç çevrimlerinde F1'i 388/(194+319+64) = 0,672 ve 190/(95+218+35) = 0,546. Eski modelde 0,216 ve 0,128. Genel F1 farkı için [5.000 çevrim bootstrap tekrarı](calibration/extended_ci.csv) standartta +18,79 puan (%95 aralık +5,40 ile +34,32), optimized modda +16,34 puan (+6,01 ile +28,79). Bunlar sabit tahminlere koşullu keşifsel aralıklardır. Çoklu deneme ve model seçim etkisini kapsamaz.

### Yanlış alarm bütçesi

Doğrulama negatifleri üzerinde örnek bir %2 üst sınır denendi. Tek modelde bütçe tek eşikte, bölünmüş politikada ana model ve genişletilmiş uzman için ayrı ayrı %1. İkisi de test öncesi sabitlenir. Bu oran işletmeden alınmış bir gereksinim değildir ve testte garanti edilmez.

| Son blok | Yalnız ana model | Bütçe iki modele paylaştırıldığında |
|---|---|---|
| Standart F1 | 0,425 | 0,619 |
| Optimize F1 | 0,470 | 0,606 |
| Güçte isabet | 37 / 15 | 168 / 95 |
| Tüm yanlış pozitifler | 90 / 81 | 74 / 65 |

Beş grup katında ortalama F1 ana modelde 0,842 / 0,832, bütçe paylaşımında 0,847 / 0,834. Ortalama yanlış alarm oranı bütçe paylaşımında %2,70 / %2,28. İlk ileri blokta F1 0,322 / 0,435'ten 0,202 / 0,378'e, ikinci blokta 0,790 / 0,589'dan 0,771 / 0,567'ye düştü. Tek bir ortak skor eşiği de denendi, son blokta ana modele ek kazanç vermedi.

### Sınırlar ve öneri

Beş grup katında eski model 0,868 / 0,835, sade sabit birleşim 0,881 / 0,844 ve genişletilmiş sabit birleşim 0,873 / 0,846 genel F1 verdi. Genişletilmiş sabit uzman tek başına ayrılmış temiz kayıtlarda 194/25.907 ve 187/21.329 yanlış alarm üretti. Bu son sayılar birleşik modelin temiz kayıt performansı değildir.

Güç uzmanı katkısını ana deneyde, diğer uzmanları ve eşik politikalarını duyarlılık analizinde raporlayın. Son blok araştırmayı yönlendirdiği için bunu bağımsız kabul testi olarak sunmayın. Farklı cihaz kodlamasında ve bağımsız toplamada yeniden doğrulama gerekiyor. Kaynak betik, enjekte edilen arıza günlüğü, doğrulayıcı ve varsa etiket gecikmesi gerekçesi üreticiden istenmeli.

## Tekrar

Depo kökünde önceki [Python ortamı](../requirements.txt) ve revision/shift altındaki dondurulmuş model skorları gerekir. Yeni çıktı dizini kullanın. Kontrollerde tüm karşılaştırmalar aynı indeksleri kullanır. 240 temel değerlendirme, 128 politika ölçümü (bazıları tekrar), 32 genişletilmiş model ve 48 bütçe ölçümü bağımsız örneklem sayısı değildir.

~~~powershell
New-Item -ItemType Directory repeat_power
New-Item -ItemType Directory repeat_power/calibration
python revision/specialists/provenance.py repeat_power/provenance.csv
python revision/specialists/labels.py repeat_power/label_check.csv
python revision/specialists/run_power.py repeat_power/ordered block
python revision/specialists/run_power.py repeat_power/group group
python revision/specialists/evaluate.py repeat_power repeat_power/report
python revision/specialists/extended.py repeat_power repeat_power/extended
python revision/specialists/validate.py repeat_power repeat_power/calibration
~~~
