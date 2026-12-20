# BLO ve BHL yük altında gerilim ve yanlış alarm deneyi

Önceki kural 12d4ac6 içindeki strict. Yeni 11 aday ve sınama sırası 6915c58 ile değerlendirmeden önce kaydedildi. Birincil aday parallel iki ayrımda %1 yanlış alarm sınırını aştı. Protokoldeki ilk alternatif sustained, yanlış alarmı iki modda azalttı. %70 gerilim recall hedefine ulaşılamadı.

## Yanlış alarm ve güç

Kayıtlı veri üzerinde ana beş katın birleşimi aşağıdadır. Yanlış alarm oranının paydası etiketli negatif satır sayısıdır.

| Mod | Önceki FP | Yeni FP | Yeni FPR | En yüksek kat FPR | Güç recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Standart | 76 | 66 | %0,367 | %0,878 | 427/508 · %84,06 | %94,38 |
| Optimize | 100 | 84 | %0,556 | %0,847 | 400/447 · %89,49 | %90,96 |

Önceki 176 yanlış alarmın 117'sinde güç puanı da eşiği geçti. Bu örtüşme tek neden göstermez. Toplam yanlış pozitif sayısı %14,77 azaldı. 217 döngüden 31'inde azaldı, 184'ünde değişmedi, ikisinde arttı. Gerçek pozitif sayısı standartta 5135'ten 5126'ya, optimizede 3856'dan 3838'e indi. Optimize güç isabeti 403'ten 400'e düştü. Önceki F1 değerleri %94,38 ve %91,02 idi.

46 ayrımın tamamında FPR %1 altında. Ayrı temiz kontrolde en yüksek oran %0,565. Güç recall her katta %80 üstünde değil. Optimize group1 sonucu 14/38. Son sıralı blokta güç 257/319 ve 180/218, F1 %91,19 ve %94,22. Son blok standart FP 24'ten 28'e yükseldi, optimize FP 23'ten 20'ye düştü. Katlar bağımsız saha denemeleri değildir.

## Aynı 540 sentetik müdahalede karşılaştırma

Gücü en az 1000 olan ve gerilimi gerçekten değişmiş satırlar kullanıldı. Herhangi bir sistem alarmı isabet sayılır. Sürücü teşhisi ölçülmedi.

| Mod | Sürücü | Önceki | sustained | Yeni recall | %95 döngü bootstrap aralığı |
|---|---|---:|---:|---:|---:|
| Standart | BLO | 1127/2333 | 1261/2333 | %54,05 | %50,10–57,54 |
| Standart | BHL | 729/1877 | 851/1877 | %45,34 | %39,47–51,75 |
| Optimize | BLO | 891/2363 | 1102/2363 | %46,64 | %41,50–51,69 |
| Optimize | BHL | 728/1903 | 807/1903 | %42,41 | %34,38–50,39 |

Yük altı satır isabeti 3475/8476'dan 4021/8476'ya çıktı. Tek kayıt birimlik sapmalarda 1025/3496 → 1320/3496. Değişmiş yüksek güç satırı bulunan 525 pencerede en az bir isabet 316'dan 348'e çıktı. Eşlenmiş temiz kopyalarda alarm 27/8476'dan 31/8476'ya yükseldi. Standart BHL eşlenmiş kontrolü 25/1877 ile %1,33 oldu. Müdahale sonrası ilk 12 satırda alarm 835/6480'den 876/6480'e çıktı (%12,89 → %13,52). Kayıtlı FPR sınırı tüm alt pencerelerde sağlanmıyor. Toparlanma hedefi karşılanmadı.

high_recall seçeneği birleşik %70,10 elde etti. Yalnız standart BLO %70'i geçti. 23 ayrımda kayıtlı FPR en az %1 oldu ve en yüksek değer %2,51'e çıktı. Bu seçenek hedefleri birlikte karşılamıyor.

## Dört çalışma

1. Her ayrımın yalnız normal eğitim döngülerinde güç ve gerilimden türetilen bölüm değerleriyle ortak ölçüm adımı arandı. Çarpımda 32768 katları ve yakın adaylar, gözlemlere dayalı bir hipotezdir. Cihazın fiziksel ölçüm yasası doğrulanmadı.
2. Durağan hız, geçiş ve hızlı hareket için normal ve sentetik sapma uzaklıklarının olasılık oranı hesaplandı. Yalnız yeni sensör güncellemelerindeki kanıt, geçmiş model puanları ile birleştirildi. Tekrarlanan aynı satırlar yeni oy üretmez.
3. Birden çok sensör aynı anda değiştiğinde ve yakın geçmişte alarm yokken ilk alarm bir örnek ertelendi. Kısa olaylar bu nedenle kaçabilir. results/sources.csv içindeki kaldırılan ve eklenen FP sütunları birincil parallel kuralına aittir. sustained için döngü sayıları audit/group_fp.csv dosyasındadır.
4. Tek kanallı gerilim dönüşü tutarlıysa eski alarmın devamı en fazla on satır kesilir. Yeni bir tek kanal değişimi veya büyük güç adımı bu durumu sonlandırır. Birincil kuralın no_reset karşılaştırmasında toparlanma alarm oranı %13,86'dan %13,78'e indi. Önceki strict sonucu daha düşüktü.

## Doğrulama ve sınırlar

Önceki çalışmalarda görülen döngüler üzerinde yeni 582097 tohumu ve dört parça kullanıldı. Standart 22 ve optimize 23 son blok döngüsünde her sürücüye altı ayrı yüksek güç başlangıcı seçildi. Her pencerede 32 satır, eğitim P99–P1 farkının %3'ü ölçeğinde ve ölçüm basamaklarına yuvarlanan gürültü kullanıldı. Döngü içindeki pencereler örtüşebilir. Bootstrap 5000 kez döngü düzeyinde yapıldı.

Model eğitiminde ve eşik kalibrasyonunda ilgili ayrımın test etiketleri kullanılmadı. Karar girdileri geçmiş ve mevcut ölçümlerdir. Kesilmiş dizi, grup sıfırlama, eski sayımları yeniden üretme ve müdahale öncesi temiz eşle aynı karar kontrolleri geçti. Seçim için son sıralı ayrımın doğrulama döngüleri kullanıldı. Bu döngüler başka gruplama şemalarında testte yer alabilir. Önceki deneylerdeki kat sonuçları da biliniyordu. Birincil kural elendikten sonra raporlanan alternatifin sonuçları bağımsız doğrulama olarak sunulmamalıdır. Yeni saha döngüsü yoktur.

Depo kökünden kayıtlı model puanları ile tekrar sınama komutu

```powershell
.\.venv-review\Scripts\python.exe revision/recovery/check_recovery.py --replay
```

Bu komut yeni bir verify klasöründe olasılık tablolarını tekrar hesaplar, seçimi ve 46 ayrımı yeniden değerlendirir ve sonuçları kayıtlı CSV dosyalarıyla birebir karşılaştırır. Önceki loaded, voltage_pair, grid ve alt deney puanları gereklidir. new_windows.py yeni bir dizin adı ile sentetik puanları yeniden üretir. run_recovery.py varsayılan windows dizinini okur ve yeni bir hedefe yazar. Spark/Kafka hattında değişiklik yapılmadı.
