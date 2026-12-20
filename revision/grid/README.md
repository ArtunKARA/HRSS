# HRSS — eşzamanlı konum ve ölçüm basamaklı gerilim

Referans 23930fd içindeki sync/stable. Eski dosyalar yerinde bırakıldı. Karar kuralı steady. İki modda da konum hedefi nokta tahmininde geçildi. Gerilim hedefi karşılanmadı.

## 1. Aynı müdahalelerde karşılaştırma

steady/replication, başlangıç tohumu 690301. Oranlar yalnızca gerçekten değişen satırlarda sistemin herhangi bir alarm üretme sıklığıdır. Arızalı sürücünün teşhis oranı veya olay başına başarı değildir.

| Mod | Aile | Önce | Şimdi | %95 döngü bootstrap aralığı |
|---|---|---:|---:|---:|
| Standart | Konum | %61,04 | 3198/4174 · %76,62 | %72,46–80,64 |
| Optimize | Konum | %59,92 | 3099/4359 · %71,09 | %67,06–75,21 |
| Standart | Gerilim | %26,26 | 1573/2978 · %52,82 | %48,19–57,64 |
| Optimize | Gerilim | %16,88 | 1344/3057 · %43,96 | %39,78–47,87 |

Her normal döngüde altı sürücünün her ailesi ayrı bir kopyada denenir. İlk değişiklik dahil gürültü yalnızca sistemde herhangi bir sensörün yenilendiği satırda güncellenir. Pencere 32 satır. Gaussian gürültünün standart sapması eğitimdeki P99–P1 aralığının %3'ü. Gerilim, eğitimde gözlenen konveyör veya ray değerlerine yuvarlanır. Bu ampirik basamaklar donanım kalibrasyonu değildir. Değişmeyen satırlar paydaya girmez. Kontrol aynı döngünün değişmemiş halidir.

## 2. Gerilim ve ray analizi

Optimize BLO geriliminde 66/461, BHL'de 140/460 satır yakalandı. BLO'daki 395 kaçırmanın 353'ünde ilgili kanal puanı ana eşiği geçmedi. Tüm gerilim kaçırmalarında bu sayı standartta 933/1405, optimizede 1358/1713. Sırasıyla 637 ve 656 kaçırmada mutlak fark yalnızca bir kayıt birimi. Kümeler örtüşebilir. Ana eşik tek karar koşulu olmadığından bu betimsel analiz nedensellik göstermez. Bir sonraki deneyde düşük genlikli sapmaların sürekliliğini aynı çalışma evresindeki eğitim örnekleriyle karşılaştırmak ve yeni döngülerde sınamak gerekir.

HR/HL konum recall değerleri standartta %78,29/%79,14, optimizede %77,72/%76,04. Her sürücü %70'i aşmadı. Örneğin optimize BLO konum %57,80. Ayrıntılar replication/devices.csv ve misses.csv içinde.

## 3. Kayıtlı veri ve yanlış alarmlar

| Beş kat birleşik | F1 | Güç recall | FPR | Ayrı temiz kontrol |
|---|---:|---:|---:|---:|
| Standart | %94,40 | 427/508 | 74/17975 | 77/25907 |
| Optimize | %91,03 | 403/447 | 100/15117 | 50/21329 |

Güç yakalama sayıları korundu. Optimize yanlış pozitif sayısı 88'den 100'e, temiz kontrol sayıları 72/38'den 77/50'ye çıktı. Dört beşli ayrım ve üç sıralı blok her modda tekrarlandı. 46 değerlendirmede iki FPR de %1 altında. En yüksek 30/3066, bir ek yanlış alarm sınırı aşar. Ayrımlar bağımsız değildir. Son blok F1 %91,51/%93,98 ve güç %80,56/%82,57. Her katta ve rayda güç koşulu sağlanmıyor. Standart block3 güç 23/34, ana HR/HL güç standartta 100/133 ve 22/34, optimizede 38/68 ve 18/22.

Sentetik eşlenmiş kontrollerde aile ortalamaları %0,05–0,46. Standart BHR özelinde konum %1,43, gerilim %1,70 ve BRU gerilim %1,01. Müdahale sonrası ilk 12 satıra kadar alarm oranı %8,28–17,93. Bu yüzden %1 sınırı tüm yerel pencereler için geçerli değildir.

## 4. Deney sınırları ve tekrar

Eğitim, kalibrasyon ve test döngü kimlikleri ayrıdır. Normal eğitim döngülerinden sentetik pozitifler, konum ve gerilim için iki farklı özellik seti ve LightGBM kullanılır. Karar anında mevcut ve geçmiş ölçümler kullanılır. Aynı ölçümün tekrarında yeni kanıt birikmez. Geçmiş alarm, hareket ve gerilim tutarlılığı denetlenir. Önceki modelin alarmı korunur. Temiz kalibrasyon döngüleri kanal eşiklerini belirler. Test etiketi, enjeksiyon zamanı veya temiz eş karar girdisi değildir.

İlk tohum 43317 ve geçmiş kat sonuçları kural geliştirme sırasında görüldü. blind adı tarihsel, bu set geliştirme verisidir. comparison.csv 11 denemeyi içerir. primary 38 ayrımda %1 sınırını aştı. variants dosyaları alternatif Python kaynaklarını saklar. steady kökündeki stress ve uncertainty ilk seriye aittir. validation.csv yalnız ek kuralı ölçer. Son tekrarda kural değiştirilmedi. Aynı son bloktaki 22/23 döngü üzerinde yeni pencere ve gürültüler kullanıldı. 5000 döngü örneklemesi seçim yanlılığını gidermez. Bağımsız saha doğrulaması için hiç görülmemiş döngüler gerekir.

Depo kökünden .\revision\grid\run_grid.ps1 çalıştırılır. Betik kayıtlı puanları okur, ayrımları, önekleri, grup sıfırlamasını ve sayımları kontrol eder. Model puanlarını sıfırdan üretmek için temiz bir çalışma kopyasında score_runs.py için yeni hedef dizin ve new_trials.py için iki ayrı yeni hedef dizin ile 43317 ve 690301 kullanılır. Politika puanları sırasıyla evidence, blind ve replication dizinlerinden okur. Her dört parçanın sıra numarası tohuma eklenir. Önceki deneylerin çıktılarına ihtiyaç vardır.
