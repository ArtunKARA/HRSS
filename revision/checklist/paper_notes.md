# Gönderilen PDF için teknik düzeltmeler

İncelenen sürümün SHA-256 değeri `9B7A67EE69301EB844F6B3075BF0FE4FE66206DA8132587DD7B2D1EB8337CD6C`. Sayfa numaraları PDF görüntüleyicisine göredir. Bunlar makaleye aktarılacak önerilerdir. Orijinal dosya değişmedi.

## Özette ve sonuçta değişmesi gereken iddialar

- PDF s. 3’teki %75 üzerinde inceleme azalması, üç bantlı canlı politika için geçerli değil. Bu ifadeyi çıkarın. S. 21 Tablo 8 ve s. 27 Tablo 16 iki farklı karar kuralına ait. Bu PDF’de Tablo 11 zamanlama tablosu ve Tablo 20 yok.
- S. 19–21 Tablo 5–7’deki yüksek sonuçlar eski protokole ait. Yeni grup ayrımında SMOTE genel üstünlüğü desteklenmedi. Eski verilerin ne zaman dengelendiğini koşu bazında doğrulamadan bu tabloları yeni testlerle birleştirmeyin. [Yeni ortak tablo](tables/comparison.csv) ana metrik ve sapmaları, [katlar](tables/all_folds.csv) eğitim sayılarını içerir.
- S. 18 bölüm 4.1’e çevrim çıkarma, eğitim/doğrulama/test sırası, normalizasyon, eşik ve geçmiş pencere ayrıntıları eklenmeli. [İngilizce metin](methods.md) bu amaçla hazırlandı.
- S. 4’te Bayraktar ve Gökçen çalışması genel motivasyon yanında anılmış. [Yayının](https://dergipark.org.tr/tr/download/article-file/1273723) s. 94 ve Tablo 4–5’indeki veri büyüklüklerini, RF sonuçlarını ve deney farkını Related Work içinde doğrudan tartışın. Yeni veri veya aynı protokolde üstünlük iddiasında bulunmayın.

## Tablo 2 ve Şekil 1–4

PDF s. 12–13’teki altı Weg alanı giriş akımı olarak tanımlanmış. [Kadomskyi, s. 2–3](https://ceur-ws.org/Vol-2845/Paper_2.pdf) HRSS değişkenlerini konum, güç ve gerilim olarak açıklıyor. Tablo 2 için “Drive position / travel signal (Weg), unit unverified” ifadesini öneriyoruz. Amper birimi ve P=VI denetimi için dayanak yok. [Veri kartı](https://www.kaggle.com/inIT-OWL/high-storage-system-data-for-energy-optimization/activity) iki orta bandın hareketli, diğerlerinin sabit olduğunu doğruluyor. Tam Almanca açılımlar ekipman sözlüğü gerektiriyor.

1. [Yeni Şekil 1](publication/fig1.pdf) çevrimdışı kıyaslamayı ve canlı RF hattını ayırır. Eski akışta GRU + SMOTE yazısı ve sistemin enerji optimizasyonu yaptığı izlenimi kaldırıldı. Bu iki hareket modu hazır kayıtlardır.
2. [Yeni Şekil 2](publication/fig2.pdf) yerleşimi sadeleştirir. Özgün çizimde kırmızı yatay bantlar, yeşil dikey raylar, turuncu standart ve mavi optimize yol gösterimidir. Sarı kutular standart referanslarını, turkuaz kutular optimize aşamaları gösterir. Sayılar işlem sırasıdır. BLO üstte, BRU altta sabittir. BHL ve BHR ortada, HL ve HR dikey raylardır. Ölçekli teknik çizim değildir.
3. [Yeni Şekil 3](publication/fig3.pdf) ileri yönde BRU → kaldırma → yatay aktarım → BLO sırasını gösterir. Standartta aşamalar 1–2–3–4, optimize modda kaldırma ve aktarma aynı 2. aşamada gerçekleştiği için 1–2–3. Ters yönde sıra tersine çevrilebilir.
4. [Yeni Şekil 4](publication/fig4.pdf) aynı anda tek bir çıkış seçen üç bantlı karar yolunu gösterir. Skor 0,2 ise normal, 0,8 ise inceleme.

## Tablo 3

PDF s. 16’da 12 hücrenin tamamı arşivdeki altı CSV ile birebir eşleşiyor. Bunlar **tam dosya** sayıları. Standart alt örnekleme dosyasında negatif sınıf 5.670, optimize dosyada 4.517. Eski metin notu 5.706 ve 4.496 dediğinden kaynak olarak CSV kullanılmalı. Yeni SMOTE eğitiminde sınıf başına standart 10.453–11.042, optimize 8.844–9.168 satır oluştu. Doğrulama ve sınama değişmedi. Tablo 3’ü “Archived full-file class counts before split” olarak açıkça işaretleyin. Bu örtüşme tek başına eski skorların hangi dosyadan üretildiğini kanıtlamaz.

## Tablo 8, 9 ve 16

- Tablo 8 ikili varsayımı için azalma = 1 − [pozitif oranı × recall + (1 − pozitif oranı) × FPR]. Sonuçlar %76,04 ve %77,18. Yalnız modelin pozitif dediği kayıtların incelendiğini varsayar. [Yeniden hesaplama](publication/table8.csv).
- Tablo 16 üç bantlı yeniden puanlamada yük = inceleme / toplam. Azalma = 1 − yük. 0,2 ve 0,8 için 42.854 / 49.552, yük %86,48 ve azalma %13,52. Alt eşik 0,4 olursa 32.316 / 49.552, yük %65,22, azalma %34,78. İncelenen tüm pozitiflerin yakalandığı varsayımıyla etkili recall %98,91’den %90,28’e iner. Otomatik alarm recall değeri her ikisinde yalnız %0,92. İnceleme sonrası varsayılan başarıyı otomatik algılama başarısı olarak vermeyin. [Eşik taraması](publication/table16.csv).
- Tablo 9 canlı kaydı ayrı. 27.986 / 31.479, yük %88,90, azalma %11,10. Saat veya iş gücü tasarrufu ölçülmedi. Dağıtımdaki eşikler kod varsayılanları. Alternatif eşiğin bağımsız optimizasyon kaydı yok.

## Şekil 5–7

[Yük haritası](publication/fig5.pdf), [çalışma süreleri](publication/fig6.pdf) ve [eşik karşılaştırması](publication/fig7.pdf) arşiv JSON verilerinden üretildi. Şekil 7’de alarm eşiği 0,8 sabit, n normal sınırı. SVG kaynakları aynı klasörde. Şekil 5’in kaynak işlem hızı uçtan uca kapasite değildir. Yeni [yerel karşılaştırma](probe4/summary.csv) ayrıca verilmelidir. Çok düğümlü üstünlük iddiası bu deneyle desteklenmez.
