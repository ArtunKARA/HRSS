# Konum ve gerilim deneyleri

Önceki kararlar 76bd564 sürümündeki joint/budget ve joint/fresh çıktılarıdır. Yeni karar **confirmed**, son %20 testi **block4**. Bu adlandırma arşiv içindir. Aynı kayıtlarla yöntem geliştirdiğimiz için sonuçlar keşifseldir.

## 1. Dosya sonu

| Ölçüt | Standart önce → sonra | Optimize önce → sonra |
|---|---:|---:|
| F1 | %70,24 → %91,75 | %74,07 → %93,86 |
| Konum TP / pozitif | 58 → 196 / 205 | 80 → 224 / 229 |
| Gerilim TP / pozitif | 25 → 70 / 72 | 8 → 46 / 48 |
| Güç TP / pozitif | 251 → 257 / 319 | 180 → 180 / 218 |
| Yanlış pozitif / negatif | 21 → 21 / 4774 | 19 → 21 / 3840 |
| Normal kontrol | 7 / 5370 | 6 / 4433 |

[Çevrimler](confirmed/cases.csv) · [Türler](confirmed/families.csv) · [Bileşen karşılaştırması](ablation.csv) · [Ek eğitimler](seeds/by_fold.csv)

Her modda dosya sırasındaki ilk yaklaşık %60 eğitim, sonraki %20 doğrulama ve son %20 testtir. Sıralama gerçek saha kronolojisi olarak doğrulanmadı. Satır bazında F1 = 2TP/(2TP+FP+FN). Dosya sonundaki çevrimleri 5000 kez iadeli örneklediğimizde sabit tahminler için %95 yüzdelik F1 aralıkları standart %87,08–95,40 ve optimize %88,85–97,24 oldu. Yöntem seçimi belirsizliği bu aralıklarda yok.

## 2. Neden iyileşti?

Birçok kayıtta tek bir konum veya gerilim kanalı, diğer kanallar sabitken değişiyor. Büyük konum sapması bekleyen eski kural küçük ama sık değişimleri kaçırıyordu. Yeni kural tek başına değişen kanalı izliyor. Bir sonraki örnekte aynı kanal tekrar değişirse alarm veriyor. Araya toplu bir güncelleme girse de değişim devam ederse bir örnek daha uyarı üretebiliyor. Kuralda kesirli basamaklar kullanılmıyor.

Güç kanalındaki bağımsız değişim önceki güç kanıtı eşiğin yarısından düşükse 12 örneklik takip başlatıyor. Bu sırada sistemin güç kanıtı yarım eşiği geçerse veya son altı örneğin en az ikisi destekliyorsa uyarı veriliyor. Bu sistem alarmı cihaz teşhisi anlamına gelmiyor. Sadece konum ve gerilim bileşeniyle dosya sonu F1 %91,18 ve %93,77. Güç takibi bu değerlere ek katkı sağlıyor.

## 3. Genel sonuçlar ve sızıntı denetimi

[Katlar](confirmed/by_fold.csv) · [Toplamlar](confirmed/pooled.csv) · [Ek dağılım](repeat/by_fold.csv) · [Güven aralıkları](confirmed/intervals.csv)

Beş ana katta birleştirilmiş genel F1 %94,25 ve %90,64. Güç duyarlılığı %84,06 ve %90,16. Yanlış pozitif oranı %0,312 ve %0,536. Yanlış pozitif sayısı önceki modele göre 55'ten 56'ya ve 73'ten 81'e yükseldi. Ayrı normal dosyalarda 14'ten 28'e ve 32'den 38'e çıktı. Oranlar satır bazındadır.

Dört farklı beş katlı dağılım ve üç sıralı blok iki modda toplam 46 değerlendirme oluşturuyor. En yüksek FPR %0,905. Her katta güç duyarlılığı %80 üzerinde değil. Örneğin standart block3'te 23/34. Ek olarak aynı son blokta dört güç öğrenicisinin rastgele tohumları değiştirilerek üçer eğitim yapıldı. Özgün güç öğrenicisinin tohumu sabit kaldı. Test çevrimleri hiçbirinde eğitim veya kalibrasyona katılmadı.

Tahmin sırasında yalnızca o ana kadar gözlenen yuvarlanmış değerler ve önceki çalışmanın aynı kata ait güç kanıtı kullanılıyor. Normal test karşılıkları yalnızca kontrol olarak puanlanıyor. Eşleştirme metadatası tahmin sonrası alt grup raporlamasında kullanılıyor. Test hataları geliştirme sırasında incelendiği için bağımsız doğrulama iddiası yok. Pilot ve sustained varyantları bazı katlarda %1 sınırını aştı. Watch varyantı standart son blokta %79,31 güç duyarlılığında kaldı. Tüm çıktılar korundu.

## 4. Yeniden çalıştırma

Depo kökünde yeni çıktı yolları kullanın. checks.py arşivdeki 46 değerlendirmeyi yeniden sayar, çevrim sınırlarını ve gelecekteki satırlar kaldırıldığında geçmiş kararların değişmediğini sınar.

```powershell
$py = '.\.venv-review\Scripts\python.exe'
& $py revision/position/monitor.py revision/position/new_main
& $py revision/position/monitor.py revision/position/new_repeat --fresh
& $py revision/position/refit.py revision/position/new_seeds
& $py revision/position/checks.py revision/position/new_ablation.csv
& $py revision/position/stress.py revision/position/new_stress
```

[Sentetik deney sonuçları](independent/summary.csv) ve [makale taslağı](manuscript.md). İlk stress klasöründe rastgele sayı üreticisi her parçada yeniden başlatılmıştır. Raporlanan independent deneyinde her modda tek akış kullanıldı.
