# EffiTrack revizyon iş planı | başlangıç 5e34bed

Eski tablolar ve model arşivdir. Ayrı dalda yalnız revision/ altına ekle. Eski skorları yeni deneylerle birleştirme. Makale kaynağı README uyarınca pakette yok. Her madde için kapatma ölçütü aşağıda.

## Öncelik 1 — bilimsel iddia

1. R3.1–2. Bayraktar ve Gökçen (2020), §§3–4 ve karışıklık matrislerini veri, ayrım, modeller ve sonuç bakımından karşılaştır. Aynı prototip ve sınıf sayıları için yeni veri iddia etme. Ana soru aynı çevrimi görmek sonucu ne kadar değiştiriyor, görülmemiş çevrim ve diğer modda hangi yöntem dayanıyor? Başarı ölçütü yüksek skor değil, aynı test satırlarında karşılaştırılabilir kanıt.
2. R3.6, R1.2. Kaynak kartı, yerel CSV ve etiket kodunu ayır. Dosya özeti, satır oranı, zaman sıfırlamaları, kesintisiz pozitif aralıklar ve sürelerini çıkar. Bağımsız arıza kimliği, tür, şiddet, enjeksiyon ve doğrulayan kişi için üretici kayıtları gerekir. Bilinmeyeni açık bırak.
3. R1.8, R3 giriş. Hazır dengeli dosyaları dışla. Her modda zaman geri dönüşlerinden grup üret. Beş katlı grup testi ve yalnız tanı için rastgele satır testi yap. Eğitim, doğrulama ve test grupları ayrık olsun. Özdeş sensör satırlarını ölç. İki yönde mod aktarımında hedefi ayara açma. Grup listesi, sınıf sayısı ve tohum kaydet.
4. R3.5. RF, XGBoost, LightGBM, CatBoost ile yalnız normal eğitimli Isolation Forest, One-Class SVM, novelty LOF ve sıkıştırmalı otoenkoderi karşılaştır. Eşikleri kaynak doğrulamasında seç. AP birincil, ROC AUC, F1, kesinlik, duyarlılık ve hata sayıları ikincil. Kat değişkenliğini göster. Aralık yakalama ve yanlış alarmı birlikte ver.
5. R3.4. RF için ham, alt örnekleme, SMOTE, sınıf ağırlığı ve gerçek pozitif zaman bloklarını tekrar örneklemeyi karşılaştır. Eğitimde görülen sensör çözünürlüğü ve çalışma durumlarına aykırılıkları ölç. Fiziksel kabul için birim, izinli faz ve tolerans doğrulaması gerekir.
6. R1.5. Tek satırın 6×3 gösterimini zamansal öğrenme olarak sunma. Grup sınırını geçmeyen geçmiş pencere ile gerçek LSTM dene. İlk satırlarda geleceği kullanma.

## Öncelik 2 — işletim ve makale

7. R1.6–7. İki eşiği yöntemlere al. Aynı payda ve politikada inceleme yükü ile azalmanın toplamı %100 olmalı. Tablo 11 ve 20 için skor, sayım, eşik ve payda izini göster. Arşiv günlüğünü yeniden say.
8. R1.1,4. 0,20–100 kayıt/sn için dağıtık mimari zorunluluğu iddia etme. Aynı yük ve modelle tek süreç ve Kafka/Spark için tekrarlı yük taraması, p95, gecikmiş kayıt, kayıp, CPU ve RAM ölç. Düğüm, çekirdek, bellek, ağ, bölüm, batch ve sürümleri çalıştırıldığı ortamdan kaydet.
9. R1.3, küçük 1–8 ve R3.3. Fiziksel düzeni tanıt, taşıma politikası ifadesini kaldır. Özet ve sonucu kısalt. Wang 2019 ve tüm atıfları eşleştir. 2.1–2.2 ayrımını ve HRSS literatürünü açıkla. SDAR, SEPAD, ADLD, SHAP, LIME, GAN ve cihaz kodlarını ilk kullanımda tanımla. Weg birimini teyit et. Şekil 2 renk, sayı ve karar sembollerini açıkla. Şekil 1/3 ve grafiklerin yazılarını baskı boyutunda kontrol et. Tablo başlıklarını düzelt. 4.8 yöntemlere, 4.4 sonuçların önüne. Bölüm 4 girişine deney sırası, 4.10 bulgularına bölüm bağlantıları ekle.

## Yayın kapısı

Her koşu yeni dizinde. Test satırı kapsamı, ayrık gruplar, metrik hesapları ve eski dosyaların değişmediği kontrol edilmeden tablo aktarma. Ham kanıtı bulunmayan iddiaları çıkar veya sınır olarak bildir.
