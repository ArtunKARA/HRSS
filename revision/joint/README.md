# HRSS deney raporu

Önerilen deney **budget**. Önceki karşılaştırma noktası 155bbe5 sürümündeki rails/locked. Rakamlar aynı beş ayrık çevrim katının satır sayımları birleştirilerek hesaplandı. F1 ve güç hedefleri mod toplamına, yanlış pozitif hedefi her kata uygulanıyor.

| Ölçüt | Standart eski → yeni | Optimize eski → yeni |
|---|---:|---:|
| Genel F1 | %84,23 → %92,00 | %75,42 → %88,20 |
| Güç duyarlılığı | 417 → 418 / 508 | 404 → 403 / 447 |
| Yanlış pozitif | 163 → 55 / 17.975 | 121 → 73 / 15.117 |
| Normal dosya | 84 → 14 / 25.907 | 54 → 32 / 21.329 |
| HR | 90 → 95 / 133 | 37 → 38 / 68 |
| HL | 20 → 19 / 34 | 17 → 18 / 22 |

[Katlar](budget/by_fold.csv) · [Toplamlar](budget/pooled.csv) · [Belirsizlik](budget/intervals.csv) · [Anomali türleri](budget/families.csv) · [Son tekrar](fresh/pooled.csv) · [Makale ve yanıt](manuscript.md)

## 1. Hareket ve zaman

Altı konum ve saniye cinsinden geçen sürenin 100 katıyla eğitimdeki normal durumlara Öklid uzaklığı ölçülüyor. İki ardışık yüksek uzaklık bir sonraki satırda alarm oluşturuyor. Tolerans eğitimdeki en uzun normal güncelleme aralığına medyan örnek aralığı eklenerek bulunuyor ve 100 ile ölçekleniyor. Tüm yuvarlanmış kanallar 0,45 saniyeden fazla sabit kaldığında çevrim sonuna kadar uyarı sürüyor. Bu varsayım uzun doğal beklemelerde riskli. Hareket kararının bir örnek gecikmesi kayıtlı etiket hizasına özgü bir tasarım tercihi.

Standart ve optimize modlarda uzayan çevrimlerde 2290/2347 ve 1388/1449, kısalanlarda 1627/1968 ve 1085/1521 pozitif satır yakalandı. Son %20 içinde bu iki aile hiç yok. Son blokta konum 58/205 ve 80/229, gerilim 25/72 ve 8/48. Son blok F1 değerleri %70,24 ve %74,07. Güç duyarlılığı %78,68 ve %82,57. Genel skor dosya sonuna genellenemiyor.

## 2. Güç ve yanlış alarm

İlk uzman eski eğitim kuralını kullanıyor. İkincisi yapay müdahale sonrası en çok 12 örneği de negatif olarak öğreniyor. Diğer üç eğitimde farklı tohumlarla iki çarpan ve iki kaydırma denemesi kullanılıyor. Her toplulukta normal olasılıklarının geometrik ortalaması alınır. Zamansal kanıt cihaz bazında biriktirilir. İki topluluğun maksimum cihaz kanıtlarının ortalaması kullanılır. Önceki güçlü karardan sonra her iki topluluk da eşiğin yarısını geçerse alarm bir satır uzayabilir.

Eşik en az −ln(0,04). Doğrulama negatifleri ile ayrı normal doğrulama satırlarının üst %0,4 sınırlarından büyük olanı da aşması gerekiyor. Hareket veya güç uyarısı yeterli. FPR = FP/(FP+TN) satır bazında ölçülüyor. Bu oran operatöre giden bildirim sayısını ölçmüyor.

## 3. Denetim

Katlar çevrim bazlı. Aynı çevrimin normal kopyası test sırasında referans olarak kullanılmıyor. Eğitim, doğrulama ve test ayrık. Eşleşme bilgileri sadece sonuçları sınıflandırmak için kullanılıyor. Altı cihazın yalnızca güç kanalında fark bulunan eşit uzunluklu çevrimleri güç alt grubunu oluşturuyor. Kayıtlı etiketlerle hesaplanan sistem alarmı ilgili cihazı doğru teşhis ettiğini kanıtlamıyor.

İlk beş kat, iki tekrar ve üç dosya sıralı blok her mod için 18 değerlendirme oluşturuyor. En yüksek FPR %0,874. Son karar sabitlendikten sonra 20261222 tohumu ile yapılan [10 ek değerlendirmede](fresh/by_fold.csv) en yüksek oran %0,771. Aynı kayıtlar farklı bölündüğü için bunlar bağımsız örneklem değil. Birçok aday aynı veri üzerinde incelendi. Test sonuçlarının tasarımı etkilemiş olması seçim yanlılığı yaratabilir. Yeni kayıtlarla dış doğrulama gerekli.

## 4. Tekrar üretim ve arşiv

Depo kökünde .venv-review ortamıyla çalıştırın. Çıktılar mevcutsa yazma işlemi durur. İlk komut yeni dağılımı sıfırdan eğitir. Aynı komut başka bir çıktı yolu ve --main ile 36 ana değerlendirmeyi üretir. İkinci komut arşivdeki eşiklerle stres testini tekrarlar. Son komut arşivdeki sayımları ve nedenselliği denetler.

```powershell
.\.venv-review\Scripts\python.exe revision/joint/fresh.py revision/joint/new_run
.\.venv-review\Scripts\python.exe revision/joint/stress.py revision/joint/budget_replay budget
.\.venv-review\Scripts\python.exe revision/joint/checks.py
```

Ara deneyler pilot, consistency, retrained, ensemble, bagged, blend, refresh ve agreement altında tutuldu. İlk üçü keşif kayıtlarıdır. Ensemble ana katları geçse de tekrarda iki yanlış alarm ihlali verdi. Bagged sürümünde otomatik konum eşiği standart group1 için %4,83 yanlış alarma yol açtı. Blend bir ek katta %1,13'e ulaştı. Refresh ve agreement güç alarmı devam koşulunu karşılaştırır. Budget doğrulamadaki güç payını %0,8'den %0,4'e indirir. Önbellekli üretim sırası recovery.py → bag.py → blend.py → budget.py. Ara dosya yolları sabit olduğundan bu sıra yalnızca boş çıktı dizinleriyle ayrı bir çalışma kopyasında kullanılmalı.
