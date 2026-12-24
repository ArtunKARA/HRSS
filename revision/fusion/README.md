**Güncelleme** — [Yeni 10 ayrım ve 56 katın tamamındaki ek sonuçlar](final.md)

# Tam sayılı güç, konum ve gerilim deneyi

**Karar** — İlk 46 ayrımda önceden belirlenen fusion kuralı optimize son blok ve group1 güç hedeflerini iki etiket düzeninde korudu. Son blok F1 iki düzende %85 üzerinde. Standart block3 güç hedefi açık. Canlı karar sistemi ve önceki deneyler değişmedi.

## Optimize son blok

| Ölçü | Özgün | Bir ölçüm önce |
|---|---:|---:|
| Önceki güç ve hareket modeli F1 | %72,18 | %71,34 |
| Asenkron değişim kuralları eklendiğinde F1 | %90,63 | %89,03 |
| Birleşik F1 | **%90,73** | **%89,13** |
| Güç isabeti | 198/218 (%90,83) | 195/218 (%89,45) |
| Yanlış pozitif | 20/3817 (%0,52) | 29/3817 (%0,76) |
| group1 güç isabeti | 34/38 (%89,47) | 33/38 (%86,84) |

Kaydırılmış değerlendirme y[t+1] ile aynı t anındaki kararı karşılaştırır. Her çevrimin son ölçümü iki koldan da çıkarılır. Özgün desteğin tamamı dahil edilirse son blok F1 %90,65. Güç duyarlılığı, yalnızca güç kanalında değişim belirlenen çevrimlerin pozitif satırlarında sistemin herhangi bir alarm verme oranıdır.

Özgün hedefte son blok konum isabeti 48/229'dan 176/229'a, gerilim 7/48'den 42/48'e çıktı. Güç isabeti değişmedi. Kazancın büyük bölümünü tek bir kanal diğerlerinden ayrı güncellendiğinde etkinleşen eski kurallar sağladı. Yeniden eğitilen modeller bu blokta asenkron kurallara ek bir gerilim satırı kazandırdı. 23 çevrim üzerinde 5000 eşlenik bootstrap tekrarıyla güç tabanına göre F1 artışı özgünde 18,55 puan (%95 aralık 8,25–34,23), kaydırılmışta 17,79 puan (7,91–32,84). Modelleri tekrar eğitme ve yöntem seçimi belirsizliği bu aralığa dahil değil.

## 46 ayrımın denetimi

Tüm kayıtlı katlarda etiketli normal ölçümlerin FPR değeri özgünde en fazla %0,8784, kaydırılmışta %0,9782. Tam özgün destekte üst sınır %0,9444, eşlenmiş temiz kayıtlarda %0,4675. En dar pay optimize group0 kaydırılmış değerlendirmede. 3067 normal ölçümde 30 yanlış alarm var. Tek bir ek alarm oranı %1 üzerine çıkarır.

| Beş ayrık grup birleşimi | F1 | Güç recall |
|---|---:|---:|
| Standart özgün | %93,38 | %81,30 |
| Standart kaydırılmış | %92,65 | %80,51 |
| Optimize özgün | %89,77 | %93,27 |
| Optimize kaydırılmış | %88,86 | %91,95 |

Güç pozitifi içeren 44 ayrımın 31'inde özgün ve 30'unda kaydırılmış güç recall %80 üzerinde. Standart block3'te 73 numaralı HL çevriminde 17/23, 74 numaralıda 1/11 ve 0/11 isabet var. Toplam 18/34 ve 17/34. Standartta daha az filtreleme yapan ikincil mixed kuralı 23/34 ve 22/34 düzeyine ulaştı. Güç alarmını sürdüren sustain kuralı kaydırılmış değerlendirmede 28 katın FPR sınırını aştı. İkincil adaylar ana sonuç yerine kullanılmadı.

## Tamsayı girdisi ve sızıntı kontrolleri

- Eğitim ve tahminden önce 18 sensör yuvarlandı. Zaman damgası korundu. states ve aligned algoritmalarının her biri konum ve gerilim için birer LightGBM modeli eğitti. Her ayrımda referans ve sentetik eğitim çevrimleri yalnız normal eğitim bölümünden seçildi. Dört model × 46 ayrım için 184 eğitim yapıldı. Eski skorlarla 92 dizi karşılaştırmasında en büyük fark sıfır. Eski skorlar yalnız denetimde okundu.
- İlk 46 ayrım için önceki tam sayı güç çalışmasının yeniden üretilmiş beşli model skorları kullanıldı. Hareket ve ray kararları yeniden hesaplandı. Eski güç kararları hem testte hem temiz kontrollerde birebir üretildi. Eski çalışmanın sonraki özel gerilim modelleri bu birleşime dahil edilmedi.
- Güç ve hareket filtresinden geçmeyen ham uyarılar ek dal tarafından geri açılmaz. Diğer durumlarda güncel konum veya gerilim uyarısına önceki iki ham alarmın desteği gerekir. Geçmiş çevrim başında sıfırlanır. İlk bölüm, tek başına test ve son çevrim kontrolleri yapıldı. Alarmın girdileri arasında test etiketi, anomali türü, çevrim numarasına özgü katsayı veya eşlenik temiz test ölçümü yok.
- Daha önce defalarca incelenen kaynak verideki bu deney keşifseldir. Aynı çevrimler alternatif ayrımlarda yeniden yer alır. group1 ve son blok birbirinden bağımsız değildir.

## Yeni sentetik çekiliş

Her iki modda temiz son blok çevrimlerinde altı sürücü ayrı ayrı sınandı. 32 satırlık pencereler, konum ve gerilim için eğitimdeki %1–99 açıklığının %3'ü, güç için ±%10–40. Gerçekten değişmiş ölçümler sayıldı. Eşzamanlı değişimde gürültü sensör yenilendiğinde güncellendi.

| Müdahale | Asenkron kurallar ile recall | Birleşik recall | Değişmeyen satırlarda alarm |
|---|---:|---:|---:|
| Sabit konum | %15,06 | %78,66 | %1,19 |
| Eşzamanlı konum | %7,98 | %69,56 | %1,18 |
| Sabit gerilim | %3,74 | %82,55 | %1,11 |
| Eşzamanlı gerilim | %2,18 | %72,29 | %2,06 |
| Güç | %74,89 | %74,92 | %0,47 |

Müdahalesiz kontrolde 132/58.818 (%0,22) alarm var. Aynı kontrol çevrimi her sürücü için tekrar kullanıldı. Enjeksiyonlu seride değişmeyen satırlar müdahale sonrasını da içerir. Bu ayrı ölçütte bazı oranlar %1'i aşıyor.

## Dosyalar

[Birincil katlar](evidence/fusion.csv) · [Aday kıyası](scores/summary.csv) · [Alt gruplar](evidence/breakdown.csv) · [Belirsizlik](evidence/bootstrap.csv) · [Sentetik sonuçlar](audit/stress.csv) · [Yeni bölmeler](replication/folds.csv)

Depo kökünden .venv-review Python ile boş çıktı konumlarında sırasıyla train.py, score.py, challenge.py, audit.py, uncertainty.py ve replicate.py çalıştırılır. Önceki HRSS veri ve kodları ile lattice/integer_replay, lattice/verified ve denetim için sync arşivleri gerekir. Betikler mevcut çıktı dizinlerinin üzerine yazmaz.
