# Yük altında gerilim tespiti · TCN ve GRU

Hiçbir aday dört sürücü-mod alt grubunda %70 üzeri recall, ana güç recall %80 üzeri ve 46 ayrımın her birinde %1 altı yanlış alarm hedeflerini birlikte sağlamadı. Önceki sustained kuralı korunuyor. Bu dizin araştırma çıktısıdır. Canlı akışa değişiklik yapılmadı.

## Yeni stres testi

| Karar | Birleşik gerilim recall | En yüksek kayıtlı FPR | FPR ≥ %1 ayrım |
|---|---:|---:|---:|
| Önceki sustained | %47,69 | %0,878 | 0 |
| TCN eklentisi | %55,39 | %2,087 | 6 |
| GRU eklentisi | %53,61 | %1,533 | 2 |
| İki ağ birlikte (joint) | %56,24 | %1,533 | 3 |
| Birincil aday (calibrated) | %57,60 | %1,337 | 4 |
| Hassas birleşim (exploratory) | %70,51 | %4,827 | 43 |
| Sıkı birleşim (conservative) | %48,06 | %0,878 | 0 |

TCN, GRU ve joint satırlarında sinir ağı ortak çekirdek alarmına eklenir. calibrated, exploratory ve conservative önceki sustained kararını da korur. 15 yeni seçenek ve iki referans results/new/comparison.csv içinde. Adayların tam karşılaştırması için aynı karar türlerini kullanın.

| Mod | Sürücü | sustained | calibrated | exploratory | conservative |
|---|---|---:|---:|---:|---:|
| Standart | BLO | %55,19 | %62,66 | %77,47 | 1377/2477 · %55,59 |
| Standart | BHL | %49,04 | %57,80 | %71,85 | 984/1986 · %49,55 |
| Optimize | BLO | %41,28 | %55,56 | %65,08 | 1009/2437 · %41,40 |
| Optimize | BHL | %44,37 | %52,92 | %66,55 | 761/1695 · %44,90 |

İki tohumun sonuçları ayrı tutuldu. Eski 582097 serisinde önceki hassas kuralın %70,10 sonucu tekrar üretildi. Aynı seride exploratory %71,72 ve conservative %47,86 verdi. Yeni 167029 serisinde 540 müdahalenin 527'sinde gerçekte değişmiş yüksek yük satırı var. Her iki seride de 22 standart ve 23 optimize döngü kullanıldı. Bir döngünün iki sürücüsü ve aynı döngü içindeki pencereler bağımsız değildir.

## Sıkı adayın etkisi

- Yeni seride sistem alarmı 4099/8595 → 4131/8595. Birim sapmada 1359/3639 → 1376/3639. En az bir uygun isabet alan pencere sayısı 353/527 → 354/527. Müdahale sonrası ilk 12 satırda alarm her ikisinde 699/6480 (%10,79).
- Aynı satırların temiz eşlerinde 47 → 59 alarm. Optimize BHL'deki 9 yeni isabete karşılık bu grupta 12 ek temiz alarm görüldü. Standart BHL'nin yerel temiz kontrolü 41/1986 (%2,06). Kayıtlı kat sınırı her yerel pencereye genellenemez.
- 5000 eşlenmiş döngü örneklemesinde birleşik recall için %95 aralık %45,56–50,58. Ham fark +0,37 yüzde puan, aralığı +0,12 ile +0,71. Temiz kontroldeki alarm artışını da çıkaran ek karşılaştırmada fark +0,23 yüzde puan, aralığı −0,18 ile +0,64. Bu tanısal ölçü tek başına operasyonel kazanç kanıtlamaz. audit/intervals.csv oranları 0–1 ölçeğinde verir.
- Kayıtlı ana beş kat birleşimi standart F1 %94,38, güç 427/508 (%84,06), FPR 66/17975 (%0,367). Optimize F1 %90,96, güç 400/447 (%89,49), FPR 84/15117 (%0,556). Bunlar sustained ile aynı.
- Son sıralı blokta standart F1 %91,19, güç %80,56. Optimize F1 %93,90, güç %82,57. Optimize block4 ve fresh0 ayrımlarında dörder ilave yanlış alarm var. Kayıtlı en yüksek FPR %0,878, ayrı temiz kontrol en yüksek %0,565. Güç isabet sayıları 46 ayrımda korundu. Her katta güç %80'i geçmiyor. Optimize group1 14/38.

## Yöntem ve veri ayrımı

1. Her mod ve ayrım için TCN ve tek yönlü GRU ayrı eğitildi. Toplam 92 ağ. Güncel ve önceki dokuz farklı sistem yenilemesi kullanılır. Başlangıçta yalnız döngünün ilk durumu tekrarlanır. TCN nedensel sol dolgu, çekirdek boyu 3 ve 1, 2, 4 genişletme katsayıları kullanır.
2. Çok değişkenli tahmin kolu konum, güç, hareket ve diğer eksenlerden gerilim için bir tahmin üretir. Çarpım uyumluluğu eğitim verisinden bulunan ölçüm adımına dayanır. Gerilim değerinin kendisi bu kolun girdi sütunları arasında değildir. Sistem yenilemeleri tüm sensörlerde gözlenen değişimden belirlenir. Sınıflandırma kolu gözlenen gerilim, tahmin hatası ve geçmişten değişmiş satır ve devam eden müdahale için iki ayrı puan üretir.
3. CUSUM benzeri tek taraflı birikim son dört geçmiş güncellemeden kanıt taşır. Hareketsiz kanalda sıfırlanır. Eşikler yalnız temiz doğrulamadaki sürücü ve hız grubundan türetilir. Son bloktaki doğrulama senaryolarında kayıtlı yanlış alarm koşulu ve yükteki dört alt grubun ortalamasıyla calibrated seçildi. Geliştirme sentetik tablolarında eski model puanları gerektiğinde sıfır olarak verildi. Sınamada aynı girdide tüm karar sistemi çalıştırıldı.
4. Karar kuralları e4a610b ile puanlama öncesi sabitlendi. Test etiketi, temiz eş ve müdahale zamanı alarm girdisi değildir. Aynı döngü kimlikleri her ayrımda eğitim, kalibrasyon ve test arasında ayrıdır. Önceki deneylerde aynı tarihsel döngüler incelendi. Yeni müdahaleler bağımsız saha doğrulaması sayılmaz. Müdahale 32 satırdır, gürültü eğitim P99−P1 farkının %3'ü ölçeğinde ve basamaklara yuvarlanmıştır. Güç en az 1000 olup gerilimi gerçekten değişmiş satırlarda sistem alarmı ölçüldü. Etiket uzatma ve kanal teşhisi yoktur.

## Tekrar üretim

Depo kökünden çalıştırılır.

```powershell
.\.venv-review\Scripts\python.exe revision/neural/audit_nn.py --replay
```

Bu komut son bloktaki dört ağı yeniden eğitir, kayıtlı ağırlıklarla ve puanlarla karşılaştırır. Önek, bağımsız döngü, gerilim girdisi ve veri ayrımı kontrollerini çalıştırır. Kalan katlar kayıtlı puanlardan okunur. Geliştirme ve sonuç tablolarını yeni klasörde hesaplayıp birebir karşılaştırır. pilot altındaki .pt dosyaları yalnız son blok içindir.

Önbelleklerin baştan üretimi için temiz bir kopyada şu betikler ve bağımsız değişkenler sırasıyla kullanılır. replay_data.py windows, drive_nets.py pilot, fit_folds.py folds, rules_nn.py validation, target_dev.py loaded_validation.csv --build, benchmark_nn.py results, audit_nn.py. Hedef dizinler önceden var olmamalı. Önceki revision alt deney dosyalarına ihtiyaç vardır. Eski çıktıları silmeyin.
