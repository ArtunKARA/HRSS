# HRSS deneyleri | Reviewer 3 için ikinci tur

**Öneri.** Bilinen modda çevrim başlangıcı güvenilir biçimde gözlenebiliyorsa, normal hareket profilinden sapmayı ve geçmiş hareketi birlikte kullanın. Ana sonucu sentetik örneksiz raporlayın. Dosya sırası, saat sapması ve mod değişimi testlerini aynı tabloda gösterin. Bu keşifsel çalışmada aynı çevrimler önceki turda da incelendi. Nihai doğrulama için yeni kayıtlar gerekir.

[Hakem yanıt taslağı](reviewer3.md) · [Özet](summary.csv) · [Ana deney](results/metrics.csv) · [Dayanıklılık](controls/stress.csv) · [Örnekleme](augmentation/augmentation.csv) · [Kayıt biçimi](format.csv)

## R3.1–2 ve R3.5 | Hangi bilgi işe yarıyor?

[Bayraktar ve Gökçen](https://dergipark.org.tr/tr/download/article-file/1273723) ile sınıf sayıları örtüşüyor. [Kadomskyi, §2 ve §4](https://ceur-ws.org/Vol-2845/Paper_2.pdf) aynı sistemde genlik, bekleme, aşama sırası ve zamanlama sorunlarını inceliyor. Bu nedenle hareketin hangi anda gerçekleştiğini sınadık. Literatürdeki çevrim sayıları ve eşik seçimleri yerel protokolle aynı kabul edilmedi. [Önceki turun 190 değerlendirmesi](../README.md) güçlü ağaçlar ve normal sınıfla eğitilen dört yöntemi içeriyor. Bu turda temsil etkisini ayırmak için aynı CatBoost kullanıldı. Önceki RF ile farkı yalnız özelliklere bağlamayın.

| Girdi | Standart F1 | Optimize F1 | Standart AP | Optimize AP |
|---|---:|---:|---:|---:|
| Ham 18 kanal | 0,429 | 0,415 | 0,350 | 0,375 |
| Yalnız geçen süre | 0,426 | 0,394 | 0,390 | 0,402 |
| Hareket geçmişi ve geçen süre | 0,721 | 0,629 | 0,807 | 0,750 |
| Normal profilden sapma | 0,804 | 0,756 | 0,886 | 0,828 |
| Birleşik | 0,839 | 0,803 | 0,902 | 0,861 |

F1 kat standart sapmaları birleşik model için 0,091 ve 0,052. Kesinlik %89,12 ve %93,01, duyarlılık %79,28 ve %70,97. Pozitif aralıklardan 80/106 ve 75/115 tanesinde en az bir isabet var. [Kim ve ark.](https://arxiv.org/abs/2109.05257) tarafından incelenen puan şişmesi riskinden dolayı tek isabet bütün aralığa yayılmadı. Birleşik ve ham modelin tüm kat tahminlerini birleştirerek hesaplanan F1 farkının eşleştirilmiş %95 bootstrap aralığı standartta +0,370–0,469, optimized modda +0,343–0,439. Çevrim bazında 5.000 tekrar, sabit eğitilmiş modeller. Yeniden eğitim değişkenliğini içermez.

### Sızıntı kontrolleri

- 21.968/23.645 ve 17.868/19.634 satırın sensör vektörü normal dosyada aynı grup numarasıyla eşleşiyor. Normal dosyanın tamamını referans olarak kullanmak güvenli olmaz. Zaman geri dönüşlerinden 106 ve 111 grup türetildi. Eşleştirme dosya düzenine dayanıyor, fiziksel olay kimliği üretici tarafından doğrulanmadı.
- Önceki beş grup katı korunuyor. Üç parça eğitim, sıradaki doğrulama için bir parça, bir parça test. Her test satırı bir kez. Doğrulama F1'i ile eşik seçiliyor. CatBoost 150 iterasyon, derinlik 6, öğrenme hızı 0,06, tohum 42. Otomatik hiperparametre araması yok.
- Referans yalnız eğitimdeki grup numaralarının normal kayıtlarından kurulur. Eğitim örneğinin kendi normal karşılığı da dışlanır. Her 0,05 zaman biriminde en son mevcut ölçümden kanala göre medyan ve %90–%10 genişliği hesaplanır. Ölçek alt sınırı 1. Sapma, mutlak ölçekli sapma ve 12 satırlık geriye dönük özetler kullanılır. Böylece ek normal kayıtların etkisi ayrı görülebilir.
- Hareket girdileri tam sayıya yuvarlanmış ölçümler, son değişimden geçen süre, ray farkları, 1/5/16/48 satır geriye değişimler ve değişen kanal sayılarıdır. Gelecek değer, çevrim uzunluğu ve grup kimliği girdi değildir. Başlangıç sinyali ve modun sahada bilindiği varsayılıyor. Sonuçların güvenilirliği bağımsız saha kaydıyla sınanmalı.

## R3.4 | SMOTE ve zaman kayması

[T-SMOTE](https://ijcai.org/proceedings/2022/334) dizi sınıflandırmasında zamansal örnekleme için ilgili bir yöntemdir. Burada her zaman adımı etiketlendiği için iki alternatif uygulandı. Biri gerçek pozitif aralıkları dengeye kadar tekrar çeker, son blok kesilebilir. Diğeri her eğitim çevrimini iki kez daha kullanır ve geçen süreye çevrim boyunca sabit ±0,05–0,35 ekler, sıfırda kırpar. Sensörler ve etiketler aynı kalır. Bu T-SMOTE uygulaması değildir.

| Yöntem | Normal saat F1, S/O | −0,25 F1, S/O | +0,25 F1, S/O |
|---|---|---|---|
| Birleşik | 0,839 / 0,803 | 0,498 / 0,511 | 0,656 / 0,635 |
| Zaman kaymasıyla eğitim | 0,818 / 0,790 | 0,663 / 0,679 | 0,739 / 0,721 |
| Gerçek blok tekrarı | 0,818 / 0,785 | 0,504 / 0,497 | 0,657 / 0,619 |
| SMOTE | 0,829 / 0,796 | 0,500 / 0,506 | 0,646 / 0,623 |

SMOTE'un **türetilmiş özellik uzayında** eklediği satırların ortalama %45,26 ve %44,86'sında bir adım önceye göre değişen kanalın son değişim yaşı pozitif. Bu tanım gereği imkânsız. İki alternatifte ihlal yok. Bu oranı ham 18 kanallı önceki SMOTE'a genellemeyin. Ham veride fiziksel uygunluk için birim, izinli faz ve toleranslar hâlâ eksik.

## R3.6 | Dayanıklılık ve veri kaynağı

- Kaynak profiliyle diğer moda doğrudan geçiş iki yönde de her satırı işaretledi. Hedefin test dışındaki normal eğitim çevrimleriyle yalnız profili yenilemek standarttan optimizeye 0,758, ters yönde 0,706 F1 sağladı. Sınıflandırıcı ve eşik kaynakta sabit. Bu, hedef normal kayıtlarına erişim gerektirir.
- Tamamen normal, eğitim dışında kalan karşılıklar üzerinde en az bir yanlış alarm standartta 49/106 ve optimized modda 46/111 çevrimde oluştu. Beş ardışık alarm şartıyla 11 ve 7'ye indi. Tüm test tahminlerinin birleştirilmiş F1'i 0,850 → 0,823 ve 0,814 → 0,769 oldu. İlk alarm en az dört örnek gecikebilir. Bu ek analizde eşik yeniden ayarlanmadı.
- Dosya sırasına göre yaklaşık %60/%20/%20 ayrımında birleşik F1 0,279 ve 0,312. Zaman kaymalı eğitimde 0,317 ve 0,343. Bu kayıtların takvim sırası doğrulanmadı. Pozitifler içinde kesirli sensör içerenlerin oranı eğitimden teste %15,2 → %87,8 ve %20,1 → %87,5. Yalnız kesirli değer kuralı son blokta 0,918 ve 0,916 F1 veriyor. Bu sonradan görülen kayıt özelliğini başarı olarak sunmayın. Ana modelde kanallar yuvarlandı. Yuvarlama diğer üretim izlerini bütünüyle ortadan kaldırmayabilir.
- [Veri kartı](https://www.kaggle.com/datasets/init-owl/high-storage-system-data-for-energy-optimization) ikili etiket sağlıyor. Bağımsız arıza kimliği, tür dağılımı, enjeksiyon, şiddet ve onaylayan kişi için kaynak günlük gerekli. R3.3 özgün şekiller için makale dosyaları gerekiyor.

## Tekrar

Depo kökünde Python 3.12 ve [sabit bağımlılıklar](../requirements.txt) kullanıldı. Kayıtlı çıktıları doğrulamak için ilk komut yeterli. Yeni koşuda boş bir üst dizin adı seçin. Kayıtlı çıktılar üzerine yazılmaz.

~~~powershell
python revision/phase/check.py revision/phase
New-Item -ItemType Directory repeat_phase
python revision/phase/run.py repeat_phase/results
python revision/phase/stress.py repeat_phase/results repeat_phase/controls
python revision/phase/augment.py repeat_phase/augmentation
python revision/phase/diagnose.py repeat_phase
python revision/phase/check.py repeat_phase
python revision/phase/summary.py repeat_phase
~~~

70 ana, 40 kontrol ve 108 örnekleme değerlendirmesi aynı test kayıtlarını farklı koşullarda kullanıyor. Bunlar 218 bağımsız örneklem değildir. Özet dosyasında transfer için mode kaynak, adapt için hedef moddur. clean satırlarında hits en az bir yanlış alarm içeren normal çevrim sayısıdır. Diğer satırlarda pozitif aralık isabetini gösterir.
