# İki etiket düzeninde yanlış alarm deneyi

Başlangıç 9c0fddc. Bu klasör bir araştırma kopyasıdır. Ham dosyalar, eski sonuçlar ve çalışan sistem değişmedi. Aynı çevrimler daha önce defalarca incelendi. Sonuçlar bağımsız test kanıtı olarak sunulmamalı.

## Sekiz katın ayrıştırılması

Aynı alarm dizisi için y[t] yerine y[t+1] kullanınca 1→0 geçişindeki alarm yanlış pozitif oluyor. 0→1 geçişinde ise yanlış pozitif sayımından çıkıyor. Her çevrimin son satırı iki karşılaştırmada da dışarıda. Payda da değişiyor. Örneğin fresh2 için 30/3050, 3 başlangıç çıkarılıp 13 bitiş eklenince 40/3044 oluyor. Eski payda sabit tutulsa da sekiz katın sekizi sınırı aşardı. En küçük düzeltme check2 için bir, en büyüğü fresh2 için on satır.

| Optimize kat | Özgün FP | Çıkan | Eklenen | Kaydırılmış FP | Filtre sonrası FP / normal |
|---|---:|---:|---:|---:|---:|
| check0 |23|3|12|32|19/3018|
| check2 |19|1|11|29|22/2875|
| fresh2 |30|3|13|40|28/3044|
| fresh4 |22|2|13|33|29/3091|
| group0 |22|0|12|34|26/3067|
| group1 |22|1|11|32|23/2837|
| repeat0 |26|2|12|36|24/3137|
| repeat3 |23|2|12|33|27/3183|

96 ek sayım 51 benzersiz satırdan, 14 çıkan sayım 8 satırdan geliyor. Eklenenlerin 51'i çoklu, 24'ü güç, 15'i konum ve 6'sı gerilim olarak sınıflandırılmış çevrimlerde. Arşiv güç alarmıyla 55, hareket alarmıyla 23, ikisiyle birlikte 9, hiçbiriyle 9 çakışma var (birbirini dışlayan gruplar). Bu çakışmalar nedensel atıf sağlamaz. alarms.csv içindeki index sıfır tabanlı veri satırı, P güç, M hareket. Çevrim türü yalnızca raporlama için kullanıldı.

## Karar ve maliyet

[Plan](protocol.md) kapsamındaki birincil guard0.8_0.9, optimize repeat3 kaydırılmış etikette 32/3183 (%1,0053) ile başarısız. Aşağıdaki sonuçlar test karşılaştırması sonrasında öne çıkarılan ikincil mixed_guard0.8 seçeneğine ait. Bu seçim keşifseldir. Tek kural istenirse guard0.8 iki modda da FPR sınırını geçiyor ancak standart kaydırılmış güç recall %81,89'a düşüyor.

Standartta high korunur. Optimize modda yalnız high alarmları arasından aşağıdaki koşullardan en az biri sağlananlar kalır.

- Hareket alarmında o andaki konum ve zaman uzaklığı arşiv eşiğini hâlâ aşıyor veya çevrimde 0,45 saniyeyi aşan güncelleme durması görülmüş.
- Güç skoru kendi eşiğine ulaşmış ve önceki skorun en az %80'i kadar veya eşik seviyesinin en az 1,5 katı.
- Hareket ve güç alarmı yoksa önceki iki ölçümde de high aktif.

Sekiz kattaki 269 yanlış pozitif 198'e indi. 31 bitiş ve 40 ortak normal alarmı elendi. Dolayısıyla etiket sınırındaki problemin tamamı çözülmedi. Aynı katlarda 211 kaydırılmış ve 240 özgün doğru pozitif de kaybedildi. Bunlar örtüşen katlardaki satır sayımlarıdır.

| Mod ve etiket | En yüksek FPR | Grup güç | Grup F1 | Son blok güç | Güç > %80 olan kat |
|---|---:|---:|---:|---:|---:|
| Standart özgün | %0,878 | 437/508 | %94,40 | %83,70 | 16/22 |
| Standart kaydırılmış | %0,938 | 427/508 | %93,34 | %81,82 | 14/22 |
| Optimize özgün | %0,721 | 392/446 | %89,27 | %80,73 | 18/22 |
| Optimize kaydırılmış | %0,938 | 382/447 | %88,02 | %78,44 | 14/22 |

Güç recall, güç çevrimlerindeki pozitif satırlarda sistemin herhangi bir alarm vermesiyle ölçüldü. Her modda bir kat güç pozitifinden yoksun. Optimize group1 kaydırılmış sonuç 12/38. Optimize son blokta 171/218, hedef için en az 175 gerekir. Eşlenik özgün ve kaydırılmış optimize grup F1 başlangıçta %90,76 ve %89,12 idi. Tam özgün desteğin maksimum FPR değeri %0,878, ayrı normal kontrollerde %0,662. Sentetik gerilim başarısı bu deneyde ölçülmedi.

## Denetim ve tekrar

Eşikler arşivden okunur. Yeni uzaklık ağacı yalnız eğitim çevrimlerinin normal verisini görür. Ayrımlar çevrim bazında ayrı tutulur. Testin normal eşi yalnız kontrol olarak ayrıca puanlanır. Etiket, çevrim türü ve sonraki satır karar girdisi değildir. Geçmiş her çevrim başında sıfırlanır. İlk yarı ve son çevrim ayrı hesaplanarak karar eşitliği sınanır. Geçmiş taramalar ve doğrulama katlarının diğer ayrımlardaki testlerle örtüşmesi nedeniyle bağımsız bir dış veri setinde yeniden sınama gerekir.

Depo kökünden .venv-review Python ile boş bir çıktı kopyasında sırayla aşağıdakileri çalıştırın. Mevcut çıktıların üstüne yazma engellenir. Arşivdeki skorlar ve veri dosyaları gerekir.

    python revision/dual/replay.py
    python revision/dual/diagnose.py
    python revision/dual/run.py va
    python revision/dual/run.py te
    python revision/dual/audit.py

[Katlar](summary/mixed.csv) · [Tüm karşılaştırmalar](summary/comparison.csv) · [Sekiz katın kayıp ve kazanımları](summary/impact.csv) · [Satır izleri](alarms.csv). va ilk doğrulama taramasını, te tüm sabit adayların tahminlerini içerir. audit.py her iki aşamayı geçici klasörde tekrarlar ve eski 92 eşlenik, 46 tam destek sayımını doğrular.
