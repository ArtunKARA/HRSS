# 56 ayrımın birlikte değerlendirilmesi

## Sonucun kapsamı

İlk [46 ayrım raporu](README.md) önceden belirlenen fusion kuralına ait. İlk testin ardından bu kuralı değiştirmeden yeni tohumla 10 ayrım kurduk. Tüm 90 model yeniden eğitildi. Yeni optimize extra1'de özgün 38/3446 (%1,103), kaydırılmış 41/3439 (%1,192) yanlış alarm çıktı. İlk kural 55/56 ayrımda sınırı geçti. Bu sonucu koruduk.

İhlali gördükten sonra [ek doğrulama deneyinde](confirmation.md) 14 seçeneği karşılaştırdık. Birincil confirm kaydırılmış son blokta %84,94 F1 ve group1'de %78,95 güç recall ile hedefleri kaçırdı. İkincil **rail** bütün istenen optimize hedeflerini aynı anda sağladı. Bu, sonuçları görülen katlardaki keşifsel bir seçim. Bağımsız başarı tahmini olarak kullanılamaz. Eski ve yeni bölmeler aynı çevrimleri farklı biçimlerde paylaşıyor.

## Ek kural

Birleşik karar negatifse alarm yoktur. Pozitifse önceki ölçüm de birleşik alarm vermiş olmalı. İki istisna var. Güç skoru kendi eşiğinin en az 1,5 katıysa veya ray bileşeni tek başına temel güç ve hareket filtresinin kaçırdığı bir alarmı eklemişse ilk uyarı korunur. Geçmiş çevrim başında sıfırlanır. Aynı kural her iki mod ve her ayrım için kullanılır. Test etiketi, gelecek sensör, özgün kesirli alan ve eşlenik normal test satırı karar girdisi değildir.

| Optimize | F1 | Güç isabeti | FPR |
|---|---:|---:|---:|
| Son blok özgün | %86,75 | 194/218 (%88,99) | 14/3817 (%0,37) |
| Son blok kaydırılmış | %85,07 | 189/218 (%86,70) | 23/3817 (%0,60) |
| group1 özgün | %88,68 | 33/38 (%86,84) | 18/2846 (%0,63) |
| group1 kaydırılmış | %87,61 | 32/38 (%84,21) | 22/2837 (%0,78) |

56 ayrımda en yüksek FPR özgün %0,7835, kaydırılmış %0,9887. Tam özgün destekte %0,8379 ve ayrı temiz kontrollerde %0,4090. Kaydırılmış extra1'de 34/3439 yerine 35 yanlış alarm olsaydı sınır aşılacaktı. Optimize son blok kaydırılmış hedeften yaklaşık 0,075 F1 puanı yukarıda.

Güç hedefi tüm katlarda karşılanmadı. 54 ölçülebilir ayrımın 35'i özgünde, 32'si kaydırılmışta %80'i geçti. Ana beş kat toplamında optimize güç %91,70 ve %89,26 iken standart %79,53 ve %77,95 düzeyine geriledi. Standart block3 iki düzende 15/34. Bu maliyet nedeniyle önceki sistemin otomatik olarak değiştirilmesi önerilmiyor.

## Kanıtlar ve tekrar

[56 ayrım](report/all56.csv) · [Adaylar](report/comparison.csv) · [Grup toplamları](report/groups.csv) · [Yeni bölme planı](replication.md) · [İlk ek test](replication/folds.csv)

İlk rapordaki adımların ardından boş çıktı konumlarında capture.py, confirm.py, confirm.py --extra, report.py ve challenge_confirm.py çalıştırılır. capture.py yeni 10 ayrımı aynı tohumla yeniden eğitir ve bütün ilk tahminlerle eşleşmeyi doğrular. report.py satır etiketlerinden ve saklanan alarm vektörlerinden 168 satırın sayımlarını tekrarlar. İlk 46 ayrım sonuçları ile ek 10 ayrım ortak eğitim verileri içerdiğinden pozitif sayıları tek toplamda birleştirilmemelidir.


[Ek stres kontrolü](report/stress.csv) aynı çekilişlerde rail için güç %71,35, sabit konum %75,39, eşzamanlı konum %63,85, sabit gerilim %79,04 ve eşzamanlı gerilim %67,11 recall verdi. Müdahalesiz kontrol %0,16. Enjeksiyonlu akışta değişmeyen satırların alarm oranı konumda %1,08, eşzamanlı konumda %1,06, eşzamanlı gerilimde %1,93 oldu. Kayıtlı 56 kat ölçütü bu ayrı stres oranlarını kapsamıyor.
