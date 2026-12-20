# Yüksek güçte BLO ve BHL gerilim deneyleri

Önceki deney 4b1a59b. Kural ve protokol sonuçlar hesaplanmadan önce 59acf8f ile kaydedildi. Öncelikli aday bounded, optimize fresh2'de 47/3066 yanlış alarm verdiği için %1 sınırını aştı. Önceden belirlenen ikinci seçenek strict bütün ayrımlarda sınırı korudu. %70 recall sağlanmadı. Eski model değiştirilmedi.

## İki ayrı sınama

Ana deney results, önceki deneyle aynı pencere üretimini yeni rastgele sayılarla tekrarlar. Pencere yükten bağımsız seçilir. İki sürücü için güç en az 1000 iken değişen satırlarda eski kural 277/776 (%35,70), strict 312/776 (%40,21) alarm verdi. Standart BLO için bu ölçüte sadece sekiz döngü katkıda bulundu. Bu küçük örnekte bounded %77,69'a ulaştı, ancak kat yanlış alarm koşulunu sağlayamadı.

Ek deney challenge, ana sonuç görüldükten sonra aynı yedi kural değiştirilmeden çalıştırıldı. Tohum 375811 artı parça numarası. Her döngüde her sürücü için yük altında başlayan altı farklı yenileme anı seçildi. 540 müdahalenin 532'sinde en az bir yüksek güç satırı değişti. 32 satırlık müdahale içinde yalnızca güç en az 1000 ve gerilim gerçekten değişmişken değerlendirme yapıldı. Bu eşik veri kaydının birimindedir. Fiziksel watt değeri olarak yorumlanmadı. Sistem alarmı ölçülüyor, kanal teşhisi ölçülmüyor.

| Mod | Sürücü | Önceki | strict | strict recall | %95 döngü bootstrap aralığı |
|---|---|---:|---:|---:|---:|
| Standart | BLO | 990/2480 | 1149/2480 | %46,33 | %41,53–50,91 |
| Standart | BHL | 732/1881 | 856/1881 | %45,51 | %38,19–52,87 |
| Optimize | BLO | 658/2443 | 889/2443 | %36,39 | %31,79–41,06 |
| Optimize | BHL | 376/1719 | 587/1719 | %34,15 | %27,48–40,96 |

Toplam 2756/8523 → 3481/8523, kazanım 725 satır. Aynı döngüdeki pencereler örtüşebilir. 5000 bootstrap tekrarında aynı döngünün pencereleri birlikte örneklendi. intervals.csv içindeki eligible ve detected alanları döngü sayısıdır. Pencere düzeyinde en az bir yük altı isabeti 276/532'den 322/532'ye çıktı (%60,53). En hassas seçenek sensitive satır bazında %60,52 gördü, ancak 10 ayrımda kayıtlı yanlış alarm oranı en az %1 oldu.

## Hata ve gecikme analizi

- Bir kayıt birimi farkta 1090/3616 (%30,14), daha büyük farklarda 2391/4907 (%48,73) satır yakalandı. Kaçırılan tek birimlik 2526 sapmanın 2140'ı ampirik güç çarpımına en fazla bir gerilim basamağı uzaklıkta kaldı. Bu örtüşme tek başına neden göstermez. diagnostics.csv ayrıntıları içerir.
- Eşlenmiş temiz pencerelerde 16/8523 (%0,19) yanlış alarm var. Müdahale sonrası ilk 12 satırda 697/6480 → 723/6480 (%10,76 → %11,16) alarm görüldü. Toparlanma hedefi sağlanmadı. bounded ve no_reset aynı yük altı yakalama ve alarm sonrası sayımları verdi. Bu örnekte erken sonlandırmanın faydası gösterilemedi.
- Kayıtlı beş kat birleşiminde standart F1 %94,38, güç 427/508, FPR 76/17975. Optimize F1 %91,02, güç 403/447, FPR 100/15117. Son blokta güç 257/319 ve 180/218. strict ile 46 ayrımın tamamında güç sayımları korundu. En yüksek FPR 30/3066, temiz kontrolde %0,623. Güç recall her katta %80 üstünde değil. Örneğin optimize group1 için 15/38.

## Yöntem ve geçerlilik

1. Her mod ve ayrımda normal eğitim döngülerinde iki ayrı LightGBM mutlak hata regresyonu gerilimi tahmin eder. Girdi konum, güç ve geçmiş hareketlerden oluşur. Eğitim içindeki iki ayrı döngü grubu dönüşümlü olarak birbirinin tahmin hatasını üretir. Bu hatalarla eğitim içi sentetik müdahaleleri tanıyan ikinci aşama eğitilir.
2. Yalnız gerçekleşmiş sistem yenilemelerinde tahmin hatası, komşu ölçüm basamaklarıyla çarpım uyumu ve önceki modellerin puanları birleştirilir. Son dört güncellemeden gelen kanıt tek yönlü sınırlı birikimle izlenir. Alarm sonlandırma kuralı küçük tek kanal dönüşleri ve yeni güç hareketlerini kullanır.
3. Ayrımların döngü kimlikleri çakışmaz. Eşikler yalnız temiz doğrulamadan hesaplanır. Geliştirme için ek model tek başına değerlendirilmiştir. Tahminde etiket, müdahale zamanı ve temiz eş girdi olarak kullanılmaz. Kod kesilmiş önekleri, grup sıfırlamasını ve müdahale öncesi kararların temiz eşlerle aynı olduğunu denetler.
4. Eski kat sonuçları geçmiş çalışmalarda görüldü. 22 standart ve 23 optimize son blok döngüsündeki yeni müdahaleler bağımsız saha verisi değildir. [inIT-OWL veri kümesi](https://www.kaggle.com/datasets/inIT-OWL/high-storage-system-data-for-energy-optimization) içindeki dört dosya, satır sonları normalize edilip baş ve sondaki boşluklar temizlendikten sonra yerel dosyalarla aynı SHA-256 değerini verdi. public_data.json bu karşılaştırmayı belgeler. Yeni saha döngüsü elde edilemedi.

## Yeniden üretim

Depo kökünde aşağıdaki komut puanları kullanarak iki deneyi de yeni bir geçici klasörde çalıştırır, tabloları tam olarak karşılaştırır ve son bloktaki yeni regresyon ve sınıflandırma modellerini tekrar eğitir.

```powershell
.\.venv-review\Scripts\python.exe revision/loaded/verify_loaded.py --refit
```

Kaynak puanları yeniden üretmek için ayrı bir çalışma kopyasında boş hedefler kullanın. load_model.py scores ile ayrım puanları, revision/grid/new_trials.py revision/loaded/replay 918351 ile ana referans ve loaded_trials.py target ile ek stres puanları üretilir. benchmark.py yeni_dizin ve benchmark.py yeni_ek_dizin --target ayrı sonuçlar yazar. Eski grid, sync ve voltage_pair sonuçları gereklidir. Araştırma kodu Spark/Kafka hattına aktarılmadı.
