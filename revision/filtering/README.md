# Yüksek güçte hassas gerilim alarmlarının filtrelenmesi

Mevcut kuralı değiştirmeme önerisi. Birincil aday guarded üç ayrımda %1 yanlış alarm sınırını aştı. Protokoldeki ilk alternatif paired 46 ayrımın tamamında sınırı sağladı, fakat %70 gerilim recall koşulunu koruyamadı. Önceki 6c92731 sonuçları yerinde duruyor. Karar kuralları 318e78b ile testten önce sabitlendi.

## Aynı referansla iki stres testi

| Kural | Eski pencerelerde recall | Yeni pencerelerde recall | Ana beş kat FP toplamı | En yüksek FPR | FPR ≥ %1 olan ayrım |
|---|---:|---:|---:|---:|---:|
| Hassas (previous) | %70,10 | %68,44 | 329 | %2,511 | 23 |
| guarded | %54,66 | %53,92 | 180 | %1,239 | 3 |
| paired | %47,78 | %48,04 | 157 | %0,938 | 0 |
| Önceki sıkı kural (sustained) | %47,44 | %48,01 | 150 | %0,878 | 0 |

Eski 582097 serisinde 5942/8476 sonucu birebir üretildi. %70 üzerinde kalabilmek için en fazla sekiz isabet kaybedilebilirdi. Yeni 761509 serisinde hassas model 5718/8355 isabet sağladı. %70'i geçmek için en az 5849 isabet gerekiyor. Yalnız alarm eleyen bir filtre bu seride eksik 131 isabeti üretemez. paired 4014 satır yakaladı. Önceki sıkı kuralla fark 3 satır, eşlenmiş %95 bootstrap aralığı −1,18 ile +1,31 yüzde puan. Yedi ek yanlış alarm ve belirsiz kazanım nedeniyle sustained korunmalı.

## Kayıtlı veri ve yanlış alarm

| paired | Önceki hassas FP | Filtreli FP | FPR | Güç recall | F1 | Son blok güç recall |
|---|---:|---:|---:|---:|---:|---:|
| Standart | 120 | 70/17975 | %0,389 | 427/508 · %84,06 | %94,35 | %80,56 |
| Optimize | 209 | 87/15117 | %0,576 | 400/447 · %89,49 | %90,93 | %82,57 |

Yanlış alarm sayısı ana beş kat birleşiminde %52,28 azaldı. En yüksek kayıtlı FPR optimize block4 için 36/3840, ayrı temiz kontrol için en yüksek FPR %0,565. Ana güç sayımları korundu. Optimize check0, fresh2 ve repeat1 ayrımlarının her birinde bir güç isabeti kaybedildi. Güç recall'ın her katta %80 üstünde olduğu söylenemez. Örneğin optimize group1 14/38.

## Yeni sentetik pencereler

| Mod | Sürücü | Hassas | paired | paired %95 aralık |
|---|---|---:|---:|---:|
| Standart | BLO | %73,72 | %53,33 | %47,58–58,92 |
| Standart | BHL | %65,86 | %47,91 | %44,13–52,12 |
| Optimize | BLO | %67,41 | %46,42 | %39,60–52,51 |
| Optimize | BHL | %64,79 | %42,92 | %34,81–50,08 |

540 müdahalenin 531'inde yük altındaki gerilim gerçekten değişti. Bu pencerelerde en az bir isabet 430'dan 354'e geriledi. Tek kayıt birimi sapmalarda 1782/3353 yerine 1263/3353 yakalandı. Müdahale sonrasındaki 12 satırda alarm 792/6480'den 683/6480'e düştü (%12,22 → %10,54). Eşlenmiş temiz pencerelerde alarm oranı 185/8355'ten 54/8355'e geriledi. Optimize BHL 26/1687 ve standart BHL 21/1649 ile bu yerel kontrollerde hâlâ %1 üzerinde. Bunlar 46 ayrımın kayıtlı FPR ölçümünden ayrıdır.

## Yöntem ve doğrulama

1. secondary.py her ayrımda yalnız normal eğitim döngülerinden türetilmiş örneklerle ikinci LightGBM sınıflandırıcısı eğitir. Güç çarpımına uygun aday gerilimleri, hareket hızını ve geçmiş sapmaları inceler.
2. gate.py eşikleri sürücü ve kararlı hareket veya geçiş evresine göre ayarlar. Temiz doğrulama döngülerindeki puanlar kullanılır. İlk doğrulama tablosu initial.csv, genişletilmiş seçenekler validation.csv, son seçim selection.csv içinde. Doğrulamada BLO ve BHL oranları yalnız ek dedektörü, fp bütün sistemi gösterir.
3. Başlangıç onayı ve alarm süresi ayrı incelendi. Sonucun hassas kararların alt kümesi olması kodda kontrol ediliyor. Bir önceki hassas modelin toparlanma kuralı korunuyor.
4. Tek basamaklık zayıf sapmalarda geçmiş yenilemelerde aynı sürücüden destek aranıyor. Aynı satırın tekrarı yeni kanıt oluşturmuyor.

Başlangıçlar güç en az 1000 iken, sürücü başına her döngüde altı kez seçildi. Pencere 32 satır, sapma ölçeği eğitim P99–P1 aralığının %3'ü. Yeni değerler eğitimden tahmin edilen basamaklara yuvarlandı. Yalnız değişmiş yüksek güç satırlarında sistem alarmı ölçüldü. Gerçek kanal teşhisi veya fiziksel saha arızası ispatlanmadı.

Test etiketi, müdahale zamanı ve temiz eş tahmin girdisi değildir. Eğitim, doğrulama ve test döngüleri her ayrım içinde ayrıdır. Eski sonuçlar biliniyordu ve bir ayrımın doğrulama döngüleri diğer şemalarda testte yer alabiliyor. Aynı son 22 standart ve 23 optimize döngüde yeni rastgele müdahaleler bağımsız saha doğrulaması sağlamaz. Aralıklar 5000 eşlenmiş döngü örneklemesine dayanır. Aynı moddaki iki sürücü için aynı döngüler birlikte örneklenir.

## Tekrar üretim

Depo kökünde PowerShell ile çalıştırın.

```powershell
.\.venv-review\Scripts\python.exe revision/filtering/verify_filter.py --replay
```

Son bloktaki ikinci sınıflandırıcıları yeniden eğitir, ön ek ve tek döngü puanlarını kontrol eder. Kayıtlı puanlardan iki seriyi ve 46 ayrımı ayrı klasörde tekrar hesaplar, sonuç tablolarını birebir karşılaştırır. draws.py ve secondary.py yeni hedef klasör adlarıyla sırasıyla yeni pencere ve sınıflandırıcı puanları üretir. Önceki revision deneylerinin kayıtları gereklidir. Eski dosyalara ve Spark/Kafka yoluna dokunulmadı.
