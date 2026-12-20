# BLO ve BHL gerilim deneyleri

Referans 150a6d2, revision/grid/steady. Bu klasör ayrı bir araştırma adayıdır. Önceki sonuçlar değişmedi. Nihai kural renew, yeni rastgele pencereler final dizininde. %70 satır recall hedefi dört alt grupta da karşılanmadı.

## Aynı pencerelerde sistem alarmı

| Mod | Sürücü | Önce | Yeni | Yeni recall | %95 döngü bootstrap aralığı |
|---|---|---:|---:|---:|---:|
| Standart | BLO | 89/354 | 144/354 | %40,68 | %25,89–56,78 |
| Standart | BHL | 133/506 | 203/506 | %40,12 | %27,37–51,71 |
| Optimize | BLO | 106/387 | 145/387 | %37,47 | %21,90–53,68 |
| Optimize | BHL | 186/566 | 278/566 | %49,12 | %36,02–61,66 |

Birleşik 514/1813 (%28,35) → 770/1813 (%42,47). Yalnız gerçekten değişen satırlar sayıldı. Alarm sürücüyü doğru teşhis etmek zorunda değil. Pencerede bir kez alarm veren sistem 67/90 pencere yakaladı. Bu başka bir ölçüttür. Ana satır hedefiyle karıştırılmamalı. verification/intervals.csv 5000 eşlenmiş döngü örneklemesi içerir. Yeni rastgele pencerelerdeki referans da aynı pencerelerden hesaplanmıştır. Eski raporun pencereleri farklıdır.

### Zorlukların dağılımı

Güç sıfırken 343/518 (%66,22), 0 ile 1000 arasında 179/452 (%39,60), en az 1000 iken 248/843 (%29,42) satır yakalandı. Bu gruplar kayıtlı güce dayalı yaklaşık çalışma evreleridir. Tam bir birim sapma olan 860 satırın 236'sı (%27,44) yakalandı. Bu satırlar evrelerle örtüşür. Özellikle hareket sırasında küçük gerilim farkları eğitim verisindeki olağan güç ve gerilim çiftlerine yakın kalabiliyor. Bunun tek neden olduğu gösterilmedi.

## Kayıtlı veri

| Ana beş kat | F1 | Güç recall | Yanlış alarm | Temiz kontrol |
|---|---:|---:|---:|---:|
| Standart | %94,38 | 427/508 · %84,06 | 76/17975 · %0,423 | 77/25907 |
| Optimize | %91,02 | 403/447 · %90,16 | 100/15117 · %0,662 | 50/21329 |

Önceki adaya göre standart yanlış pozitif sayısı 74'ten 76'ya çıktı, optimize doğru pozitif sayısı 3857'den 3856'ya düştü. Son sıralı blokta F1 %91,51 ve %93,98, güç recall %80,56 ve %82,57. Tüm 46 ayrımda güç yakalama sayısı korundu. Her ayrımda %80 geçilmedi. Standart block3 sonucu 23/34. Güç örneği olmayan ayrımlar boş bırakıldı. Her ayrımda hem kayıtlı hem temiz kontrol yanlış alarmı %1 altında. En yüksek 30/3066 (%0,978), tek ek hata ile sınır aşılır.

BLO ve BHL sentetik müdahalelerinin eşlenmiş temiz kontrollerinde 1/1813 alarm var. Müdahaleden sonra en fazla 12 satır boyunca süren alarmlar ise 66/1069'dan 81/1069'a çıktı (%6,17 → %7,58). Alarm sonlandırma hedefi sağlanmadı. Bu pencereler ana test FPR'sinden ayrı bir iyileşme süresi ölçüsüdür. Yeni konum stresinde standart %73,68, optimize %71,01. İki modda da önceki adayla aynı satır sayısı yakalandı.

## Yöntem ve sınırlar

1. pair.py, her ayrımın normal eğitim döngülerinde ayrı LightGBM eğitir. sequence.py ikinci bir modelle art arda gelen küçük sapmaları öğrenir. Yenilemelerde konum değişimi, güç, gerilim ve geçmiş ölçümler kullanılır. Normal durum ve sentetik eğitim müdahaleleri aynı eğitim gruplarında kalır.
2. evaluate.py bekleme, düşük güç ve hareket koşullarını denetler. Güç değerinin 32768 katları eklenince komşu gerilim basamaklarından birine bölünebilmesi deneysel bir özellik olarak kullanılır. Fiziksel cihaz yasası olduğu varsayılmamalıdır. Zayıf sapmalar için geçmiş beş güncelleme incelenir. Aynı değeri taşıyan satırlar yeni kanıt üretmez.
3. Küçük ve tek kanallı gerilim değişimi yakın geçmişteki alarmın ardından gelirse önceki alarm en fazla on satır bastırılabilir. Yeni tek kanal değişimi veya büyük güç adımı bu durumu keser. Gerçek bir ikinci arızayı da maskeleyebilir. Bu nedenle mevcut adayı üretime almadık.
4. Eğitim, kalibrasyon ve test grupları ayrıdır. Test etiketi, temiz eş ve müdahale zamanı karar girdisi değildir. Önceki 690301 serisi ve tarihsel kat skorları 13 adayın geliştirilmesinde görüldü. Bu yüzden geçmiş katlar bağımsız kabul testi sayılamaz. Yeni seri 821479 ile başlar, dört parçada tohuma parça sırası eklenir. Kural yeni seri değerlendirilmeden sabitlendi. 32 satırlık tek kanal müdahalesi sistem yenilemelerine hizalıdır. Gürültü standart sapması eğitim P99–P1 aralığının %3'üdür ve gerilim eğitimden türetilen ölçüm basamaklarına taşınır. Her iki model aynı girdide karşılaştırıldı.
5. Mevcut 106 standart ve 111 optimize döngünün tamamı eski grup deneylerine girdi. Yeni seri aynı son 22 ve 23 döngüde yeni müdahaleler kullanır. Yeni saha döngüsü yoktur. Bootstrap aralıkları model seçimi belirsizliğini kapsamaz.

## Tekrar üretim

Depo kökünde PowerShell ile çalıştırın.

```powershell
.\.venv-review\Scripts\python.exe revision/voltage_pair/replay.py --refit
```

Betik ayrı bir replay dizini oluşturur, kayıtlı puanların ve kodun özetlerini kontrol eder. --refit son blok için iki yeni modeli her modda yeniden eğitir ve yeni seri puanlarını, kesilmiş önekleri ve son döngüyü karşılaştırır. Diğer ayrımlar kendi kayıtlı puanlarından okunur. İki seri yeniden değerlendirilir ve CSV tabloları karşılaştırılır. Önceki grid ve sync dosyaları gereklidir. Puanların tamamını yeniden üretmek için pair.py ve sequence.py sırasıyla yeni ve ayrı hedef dizinleri kabul eder. grid/new_trials.py yeni bir hedef ve 821479 ile önceki modelin yeni seri puanlarını üretir. Mevcut dizinlerin üzerine yazılmaz.

verification/development.csv geliştirme sonuçlarını, archive1.json ve archive8.json karar fonksiyonlarını, her aday klasörü kendi config.json ayarlarını içerir. final/devices.csv sürücü sonuçlarını, final/trials.csv eşlenmiş sayımları ve final/by_fold.csv kat sonuçlarını verir.
