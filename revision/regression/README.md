# HRSS | Güç tahmini, alarm sayısı ve duyarlılık

**Karar.** Ana karşılaştırma için doğrulamada seçilen kuralı (selected) ve önceki paylaştırılmış bütçeyi (old_split) birlikte gösterin. Beş ayrık çevrim katının toplamında iki modda da güç duyarlılığı %70'i geçti ve yanlış pozitif sayısı düştü. Son blokta optimize modun yanlış pozitif sayısı ise arttı. Sonuçlar saha garantisi vermiyor.

[Denetlenmiş sonuçlar](verified/summary.csv) · [Çevrimler](verified/cases.csv) · [Belirsizlik](verified/intervals.csv) · [Regresyon](results/regression.csv) · [Eşleştirilmiş senaryolar](verified/matched.csv) · [Vektörel şekil](verified/comparison.pdf) · [Hakem metni](response.md)

![Beş kat karşılaştırması](verified/comparison.png)

## Ana sonuçlar

Güç alt grubu yalnız güç kanalı farklı, normal eşiyle aynı uzunluktaki çevrimlerdir. Payda bu çevrimlerdeki pozitif satırlardır. Sayaçlar satır düzeyindedir. Bir çevrimdeki art arda yanlış pozitifler tek bir operatör bildirimi sayılmadı. Temiz dosyalar farklı bir kontrol olup aynı kök çevrimlerin normal karşılıklarını içerir. İki tablodaki sayımlar birbirine eklenmemelidir.

| Beş kat toplamı | Standart önceki → yeni | Optimize önceki → yeni |
|---|---:|---:|
| Güç isabeti | 294 → 366 / 508 | 200 → 379 / 447 |
| Güç duyarlılığı | %57,87 → %72,05 | %44,74 → %84,79 |
| En az bir isabet olan güç çevrimi | 12 → 14 / 16 | 14 → 15 / 16 |
| Tüm negatiflerde yanlış pozitif | 494 → 407 | 343 → 245 |
| Normal dosyada yanlış pozitif | 475 → 268 | 326 → 103 |
| Normal dosyada alarm alan çevrim | 63 → 36 / 106 | 59 → 34 / 111 |
| Bütün sınıflandırma satırlarında birleşik F1 | 0,855 → 0,856 | 0,840 → 0,844 |

Önceki sabit 0,95 eşikli model (old_fixed) ayrı bir karşılaştırmadır. Duyarlılıkları %64,37 ve %52,35, yanlış pozitifleri 792 ve 410, birleşik F1 değerleri 0,881 ve 0,853 idi. Yeni politika bu sabit modele göre genel F1'den ödün veriyor. Her iki tabanın tahminleri ve skorları eski dosyalarla yeniden karşılaştırıldı.

Beş katın güç çevrimlerini 5.000 kez tekrar örnekleyerek elde edilen koşullu %95 aralıklar %57,55–83,68 ve %71,83–93,14. Az sayıda çevrim, modellerin yeniden eğitilmemesi ve tekrarlı araştırma nedeniyle özellikle standart modda %70 alt sınır olarak savunulamaz.

## Dosya sırasındaki son blok ve diğer ileri bloklar

| Politika | Standart güç | Optimize güç | Standart / optimize yanlış pozitif |
|---|---:|---:|---:|
| Önceki sabit | 194/319 | 95/218 | 206 / 112 |
| Önceki bütçeli | 168/319 | 95/218 | 74 / 65 |
| Aynı bütçe, yeni güç modeli | 233/319 | 181/218 | 93 / 102 |
| Doğrulamada seçilen | 232/319 | 181/218 | 64 / 88 |
| Sıkı eşik (strict) | 206/319 | 170/218 | 46 / 64 |

Seçilen kuralın son blok duyarlılıkları %72,73 ve %83,03, %95 aralıkları %53,17–86,38 ve %58,17–97,84. Sıkı politika optimize modda son blok yanlış alarmını düşürür ve %77,98 duyarlılık sağlar. Standartta %64,58'e geriler. Modlara göre sonradan politika seçimi bu testte doğrulanmış kabul edilmedi.

İlk ileri test bloğunda yalnız güç değişen pozitif örnek yok. Orta blokta seçilen kural standartta 16/34, optimize modda 16/22 yakaladı. Standart modda 115 yanlış pozitif var, eski bütçeli modelde 108 idi. Sıralama dosya sırasıdır. Takvim kronolojisi doğrulanmadı.

## Yöntem

1. Önceki üç ileri blok ve beş grup katı aynen tekrarlandı. Her mod ve kat için eğitim grupları ikiye bölündü. İlk yarının normal karşılıklarında LightGBM mutlak hata regresyonu ile cihaz, konum, gerilim, komşu kanallar ve yalnız geçmiş farklardan beklenen güç tahmin edildi. İkinci yarının normal kayıtlarına ±%8–48 aralığında rastgele çarpan ve toplamsal sapma uygulanarak güç uzmanı eğitildi. Uzman aynı satırların değiştirilmemiş örneklerini de görür. Eğitim normal kayıtları ile test ve doğrulama girdileri arasında birebir sensör eşleşmesi denetlendi.
2. Girdiler yuvarlandı. Uzman tahmin hatasını ve kısa geçmişi kullanıyor. Genişletilmiş sürümde güç değerinin 32.768 adımlar ve gerilim çevresindeki yakın tamsayılarla uyumu da sınanıyor. Bu, eğitim dosyalarındaki sayısal örüntüye dayalı bir varsayımdır. Akım ölçümü veya PLC kodlaması doğrulanmadı. Kayıt biçimi değişirse öğrenilen ilişki bozulabilir. Tek başına büyüklük hatasıyla aynı %1+%1 bütçede beş kat güç duyarlılığı %68,50 ve %54,81, ek kayıt özellikleriyle %72,64 ve %86,13. Kazancın önemli kısmı bu özelliklere bağlı.
3. Ana LightGBM önceki dondurulmuş modeldir. Ayrılmış normal dosya tahminleri için yeniden eğitildi, tüm doğrulama ve test skorları eski kayıtlarla eşleştirildi. Model girdisine test grubunun normal ikizi, grup kimliği, gelecekteki satırlar, gerçek anomali tipi veya kesirli olma bayrağı verilmedi. Alt grup kimlikleri tahmin sonrasında kullanılır. Aynı test setleri önceki araştırmalarda incelendi. Sonuçlar keşifseldir.
4. Ana model ve güç uzmanı eşiklerinden herhangi biri aşılınca alarm üretilir. Eski ve yeni split seçeneklerinde doğrulamadaki negatif örneklerde her kola %1 pay, strict için %0,5 pay verildi. Seçilen politikada ana modele %0,25, uzmana %1 verildi. Anlık skor, bir adım geçmiş, iki ardışık isabet, ağırlıklı ortalama ve medyan seçenekleri içinde simüle edilmiş doğrulama isabet oranı eksi normal doğrulama yanlış pozitif oranının dört katı en yüksek olan kural seçildi. Bunlar araştırma tercihleridir. Eşikler test sırasında değişmez ve testte aynı oran garanti edilmez.
5. Fazı hareketli/durağan olarak son dört konum adımıyla yaklaşık belirleyen cihaz bazlı alternatif de denendi. Beş kat duyarlılığı %68,11 ve %79,19, yanlış pozitifleri 603 ve 392 oldu. Bu nedenle birincil seçim olmadı. Doğrulama seçimi ve diğer alternatifler ilk keşifsel sonuçlar görüldükten sonra geliştirildi. Yeni bir makine veya bağımsız saha serisi kullanılmadı.

## Regresyon ve cihaz sınırları

Beş katın ortalama mutlak hataları BHR'de sabit medyan tahmininden regresyona geçince standartta 6.196'dan 457'ye, optimized modda 4.488'den 1.081'e indi. HR'de 5.043 → 2.380 ve 4.762 → 3.145 oldu. Birimler dosya değerleridir. Güç alt grubunda BHR'de 97/108 ve 85/97 pozitif satır yakalandı. HR'de yalnızca 57/133 ve 30/68. Standart 100, 101 ve optimize 104 numaralı HR çevrimleri tamamen kaçtı. HL standartta 6/34. Toplam hedef bütün cihazlarda karşılanmıyor.

## Kontrollü stres testi

Son bloğun ayrılmış temiz kayıtlarında her cihaz ve 8, 24, 48 örnek süresi için aktif tek pencere seçildi. Her pencereyi aynı konumda 0,60, 0,75, 0,85, 1,00, 1,15, 1,25, 1,40 çarpanlarıyla sınadık. 742 farklı pencere ve 5.194 koşul var. Pencereler bağımsız saha olayı değildir. Başlangıçlar yalnız test verisi üreticisinde kullanıldı. Skor, birleştirilmiş sistemden ayrı olarak değiştirilen cihazın kendi güç uzmanında, enjeksiyon aralığındaki işaretlenen satır oranıdır. Sıfır değişimde 9.408 standart satırda 12, 8.928 optimize satırda 1 yanlış pozitif görüldü. Değişim senaryolarındaki oran standartta %50,6–64,2, optimize modda %58,4–68,7. Bu koşullarda %70 gösterilemedi. Yapay sensör değişimleri mekanik arıza doğrulaması değildir.

## Tekrar

Depo kökünde önceki Python ortamı ve revision/shift, revision/specialists kayıtları gerekir. Yeni kök dizini kullanın. Çıktılar mevcut dizine yazılmaz. Son komutlar makale için şekli oluşturur.

~~~powershell
New-Item -ItemType Directory repeat_power_reg
python revision/regression/pilot.py repeat_power_reg/ordered block
python revision/regression/pilot.py repeat_power_reg/group group
python revision/regression/controls.py repeat_power_reg/clean
python revision/regression/compare.py repeat_power_reg repeat_power_reg/results
python revision/regression/stress_power.py repeat_power_reg repeat_power_reg/validation
python revision/regression/audit.py repeat_power_reg repeat_power_reg/verified
python revision/regression/matched.py repeat_power_reg repeat_power_reg/verified/matched.csv
python revision/regression/figure.py repeat_power_reg
~~~
