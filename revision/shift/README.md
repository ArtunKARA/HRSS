# Dosya sonundaki performans kaybı | HRSS deney turu 3

**Sonuç.** Son blokta en büyük sorun, eğitimde sık görülen süre değişimleri yerine az sayıdaki kanalda yoğunlaşan sapmalar. Özellikle güç kanalı değişimlerini kaçırıyoruz. Yeni girdilerle iki modda da ilerleme var. Optimize moddaki fark için belirsizlik yüksek. Aynı son blok önceki çalışmada da görüldüğünden buradaki hiçbir sonuç bağımsız saha kabulü sayılmamalı.

[Çevrim teşhisi](report/cycles.csv) · [Modeller](report/models.csv) · [Eşleştirilmiş farklar](report/paired.csv) · [Hız deneyi](report/clock.csv) · [Bağımsız doğrulama planı](protocol.md)

## 1. Dağılım nerede değişiyor?

Zaman sıfırlamalarından türetilen gruplar dosya sırasıyla yaklaşık %60 eğitim, %20 doğrulama ve %20 test olarak ayrıldı. Normal karşılık dosyalarıyla her grubun uzunluğu ve kanalları karşılaştırıldı. Son 45 grubun tamamında iki dosyanın zaman dizileri birebir aynı. Standartta 20 tek kanal, 2 özdeş grup, optimized modda 18 tek kanal, 3 çok kanal ve 2 özdeş grup var. Bu sınıflar kayıt farkını gösterir. Arıza nedeni veya bağımsız olay kimliği değildir. Eşleme sıra numarasına dayanır.

| Pozitif satırların bulunduğu grup | Standart eğitim | Standart doğrulama | Standart son | Optimize eğitim | Optimize doğrulama | Optimize son |
|---|---:|---:|---:|---:|---:|---:|
| Uzunluk farklı | 2703 | 1612 | 0 | 2073 | 897 | 0 |
| Tek kanal farklı | 257 | 102 | 596 | 401 | 64 | 495 |
| Birden çok kanal farklı, eşit uzunluk | 260 | 140 | 0 | 349 | 140 | 98 |
| Anomali oranı | %25,0 | %34,3 | %11,1 | %26,2 | %24,9 | %13,4 |

Doğrulama da son bloğa benzemiyor. Eşik bu nedenle taşınamayabilir. Ancak düşüş yalnız eşikte değil. Sabit profilin son blok ortalama kesinliği (AP) 0,356 ve 0,421. Önceki [kesirli değer denetimindeki](../phase/format.csv) kayıt ipucu özellikle bu blokta baskın. Bu turda bütün modellerin sensör girdileri yuvarlandı. Kesirli olma bayrağı, gelecekteki ölçümler, çevrim sonu, arıza türü veya test grubunun normal eşi tahminde kullanılmadı.

### Son blokta hangi pozitif satırlar yakalandı?

| Farkın görüldüğü kanal | Standart önceki → RF | Optimize önceki → RF |
|---|---:|---:|
| Konum (Weg) | 98 → 128 / 205 | 83 → 120 / 229 |
| Güç | 1 → 40 / 319 | 2 → 10 / 218 |
| Gerilim | 9 → 58 / 72 | 0 → 3 / 48 |
| Çoklu | yok | 32 → 41 / 98 |

Sayım çevrimin değişen kanalına göre gruplandı. Her pozitif satırın bizzat o kanalda değiştiği varsayılmadı. RF en az bir pozitif satır yakalanan çevrim sayısını 9/20'den 13/20'ye ve 10/21'den 15/21'e çıkardı. Aynı anda yanlış pozitif sayısı 70'ten 200'e ve 41'den 113'e çıktı.

## 2. Modeller ve geçmiş bilgisi

| Yöntem | Standart beş kat F1 | Optimize beş kat F1 | Standart son F1 | Optimize son F1 |
|---|---:|---:|---:|---:|
| Önceki sabit profil CatBoost | 0,839 | 0,803 | 0,279 | 0,312 |
| Genişletilmiş CatBoost | 0,851 | 0,807 | 0,456 | 0,340 |
| LightGBM | 0,866 | 0,812 | 0,393 | 0,390 |
| XGBoost | 0,857 | 0,794 | 0,398 | 0,354 |
| Random Forest | 0,860 | 0,816 | 0,442 | 0,395 |
| Tek yönlü GRU | 0,835 | 0,743 | 0,162 | 0,163 |
| Beş model skor ortalaması | 0,869 | 0,809 | 0,424 | 0,383 |

Önceki 168 özelliğe 108 özellik eklendi. Eğitimdeki diğer normal çevrimlerin medyan profilinde mevcut ölçüme en yakın aşama ±1,2 zaman biriminde aranıyor. İleri adaylar geçmişte öğrenilmiş normal şablondan gelir. Mevcut çevrimin ileri örneklerine erişim yok. Aşama sapmaları, kanalın normalde görülen en yakın değerine uzaklık, kanal ailesi içindeki uç değerler ve son sekiz satırın özeti kullanılıyor. Sabit profili tamamen kaldırmak (aligned) beş kat F1'ini 0,722 ve 0,598'e düşürdü.

GRU her çevrim başında sıfırlanır, eğitim ölçeklemesi, 48 gizli birim ve 18 epoch kullanır. Tüm modellerde eşik yalnız doğrulama F1'iyle belirlenir. [Ağırlık deneyi](balance/scores.csv) sadece eğitimde, normal eşinden farklı veya aynı uzunlukta olan iki grubun pozitif ağırlığını eşitler. RF son blokta 0,463 ve 0,320 sonuç verdi. İki modda tutarlı kazanç yok.

## 3. Saat ve hız

[Stres testi](speed/scores.csv) zaman damgalarını 0,90 ve 1,10 ile çarptı veya t + 0,30 sin(0,65t) kullandı. Fiziksel hız ölçülmedi. Satır sırası, sensör ve etiketler sabit. Eğitimde ayrıca çevrim başına 0,85–1,15 katsayısıyla bir kopya kullanıldı. Bu, saat ölçeği stresidir. Gerçek hız değişirken güç ve örnek sayısı da değişebilir.

Standart / optimize beş kat F1, sabit profilden zaman artırımlı eğitime geçince kısa saat senaryosunda 0,404 / 0,388'den 0,498 / 0,471'e, uzun saatte 0,448 / 0,428'den 0,507 / 0,486'ya yükseldi. Ölçülen saatte 0,839 / 0,803'ten 0,779 / 0,689'a düştü. Ayrı normal kayıtlarda yanlış pozitif oranı %2,39 / %1,23'ten %5,77 / %6,79'a çıktı. Bu yöntemi varsayılan olarak önermiyoruz.

## 4. Güvenilirlik

Üç ardışık değerlendirme yapıldı. İlk %20, %40 ve %60 eğitim için kullanıldı. Her defasında takip eden yaklaşık %20 doğrulama, sonraki %20 test. RF standart modda sırayla 0,738 / 0,825 / 0,442, optimize modda 0,670 / 0,714 / 0,395 F1 verdi. Dosya sırası takvim tarihi olarak doğrulanmadı. Beş grup katında her satır bir kez test edildi. Daha önceki sabit profil tahminleriyle sayısal eşleşme, grup ayrımı, normal referans örtüşmesi, geçmiş pencere değişmezliği ve metrikler denetlendi.

Sabit tahminler üzerinde 5.000 eşleştirilmiş çevrim bootstrap tekrarı ile son blok RF eksi önceki model F1 farkı standartta +16,32 puan (%95 aralık +1,86 ile +34,07), optimize modda +8,39 puan (−1,76 ile +20,26). Bunlar çoklu model araması ve yeniden eğitim belirsizliğini içermez. Kat ortalamaları ile birleşik tahmin F1'i farklıdır. Son blok daha önce incelendiğinden sonuçlar keşifseldir. Yeni bağımsız kayıt yok.

## Ek deney | Güç ve gerilim

[Hakem yanıtı](reviewer3.md) · [Son blok ve erken bloklar](power/scores.csv) · [Beş kat](power_group/scores.csv) · [Kanal hataları](report/power_channels.csv) · [Son blok farkları](report/power_effect.csv) · [Birleşik kat farkları](report/power_group_effect.csv)

Eğitimde normal çevrimlerden cihaz başına gerilim düzeyindeki güç dağılımı öğrenildi. Gerilim için en yakın gözlenen değer, güç medyanından ölçekli sapma, yuvarlanmış güç/gerilim oranının tam sayıya uzaklığı, sıfır gerilimde güç varlığı ve geçmiş 12 satır özetleri kullanıldı. Bunlar ampirik ilişkilerdir. Sayısallaştırma biçimi değişirse performans değişebilir. Bu keşifsel yöntem testte gözlenen hata örüntülerinden sonra geliştirildi.

| LightGBM | Standart F1 | Optimize F1 |
|---|---:|---:|
| Ek elektriksel özelliklerle beş kat ortalaması | 0,8683 | 0,8353 |
| İlk ileri test bloğu | 0,7426 | 0,5620 |
| İkinci ileri test bloğu | 0,7582 | 0,5087 |
| Son blok | 0,4412 | 0,4730 |

Son blokta önceki sabit profilli CatBoost'a göre fark +16,21 ve +16,14 puan. Eşleştirilmiş bootstrap %95 aralıkları +1,59 ile +34,22 ve +4,22 ile +29,85 puan. Elektrik özellikleri eklenmeden aynı LightGBM son blokta 0,3931 ve 0,3900 aldı. Son blokta model her modda 210 pozitif satırı yakaladı. Yalnız güç kanalı farklı çevrimlerde 43/319 ve 16/218 isabet var. Yanlış alarm sayısı eski 70 ve 41'den 146 ve 85'e yükseldi. Bir önceki optimize blokta yanlış pozitif oranı %51,7. Bu koşullarda model saha alarmı için hazır değil.

Toplam 348 değerlendirme koşulu aynı veriyi farklı biçimlerde kullanır. 128 model, 12 ağırlık, 180 zaman ve kontrol, 28 elektrik özelliği değerlendirmesi. Model seçimi sonrası bağımsız doğrulama gereklidir.

## Yeniden çalıştırma

Depo kökünde Python 3.12 ve [önceki ortam](../requirements.txt) kullanıldı. Çıktılar mevcut klasörün üzerine yazılmaz. Doğrulama için check_shift.py ilk argüman olarak revision/shift ve ikinci argüman olarak yeni bir klasör de alabilir. Aşağıda yeni koşu için eski sonuçlarla aynı dizin düzeyi korunur.

~~~powershell
New-Item -ItemType Directory revision/repeat_shift
python revision/shift/bench.py revision/repeat_shift/ordered block
python revision/shift/bench.py revision/repeat_shift/group group
python revision/shift/speed.py revision/repeat_shift/speed
python revision/shift/balance.py revision/repeat_shift/balance
python revision/shift/power.py revision/repeat_shift/power
python revision/shift/power.py revision/repeat_shift/power_group group
python revision/shift/check_shift.py revision/repeat_shift revision/repeat_shift/report
python revision/shift/power_check.py revision/repeat_shift
python revision/shift/power_group_check.py revision/repeat_shift
~~~
