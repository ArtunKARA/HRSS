# Word kontrol listesi ile teknik kanıtların eşleştirilmesi

Kaynak EffiTrack_CodePart_Revizyon_Checklist.docx. Satır sırası özgün dosyaya göre korundu. Tamam, belirtilen teknik çıktının üretildiğini ifade eder. Makalenin düzenlendiğini veya hakemin onay verdiğini göstermez. Kısmi maddelerde eksik birincil kanıt belirtilmiştir.

| No | Öncelik | Özgün görev | Durum | Kanıt ve sınırlar |
|---|---|---|---|---|
| 1.1 | P0 | Orijinal veri setindeki normal ve anomali kayıt sayılarını belirlenmesi. | Tamam | [Sekiz CSV’nin sınıf sayıları ve SHA-256 özeti çıkarıldı.](audit/table3.csv) |
| 1.2 | P0 | %23 anomali oranının nasıl oluştuğunu ve etiketlerin kaynağını araştırılması | Kısmi | [Oranlar hazır Labels sütunundan doğrulandı. İlk etiket üretim ve onay kayıtları yok.](methods.md) |
| 1.3 | P0 | Timestamp, çalışma döngüsü, anomali türü ve olay kimliği bilgilerinin varlığını kontrol edilmesi. | Tamam | [Zaman var. Çevrimler zaman sıfırlamasından türetildi. Tür ve bağımsız olay kimliği sütunları yok.](audit/intervals.csv) |
| 1.4 | P0 | Train/test ayrımının SMOTE ve normalizasyon parametrelerinin öğrenilmesinden önce yapıldığını doğrulanması | Tamam | [Yeni protokolde önce çevrim ayrımı var. Eski skorların üretim sırası garanti edilemiyor.](benchmark.py) |
| 1.5 | P0 | Aynı anomali olayına ait kayıtların eğitim ve test kümelerine dağılıp dağılmadığını kontrol et. | Tamam | [Çıkarılan kesintisiz pozitif aralıkların üç küme arasında kesişimi sıfır. Harici olay kimliği bilinmiyor.](audit/isolation.csv) |
| 1.6 | P0 | Table 3’teki dengelenmiş veri sayılarının hangi veri kümesine ait olduğunu doğrulanması. | Tamam | [PDF s. 16’daki 12 hücre tam CSV’lere eşit. Eğitim katı sayılarını ayrı raporladık.](paper_notes.md) |
| 2.1 | P0 | Mevcut random split sonuçlarını referans olarak korunacak. | Tamam | [Eski rastgele RF tahminleri ve sonuçları değişmedi.](audit/p0.csv) |
| 2.2 | P0 | Veri yapısına uygun temporal split veya event-based split uygulanacak. | Tamam | [5 katlı ayrık çevrim protokolü iki modda uygulandı.](audit/isolation.csv) |
| 2.3 | P0 | Dengeleme işlemlerini yalnızca eğitim kümesinde gerçekleşmeli. | Tamam | [Dengeleme yalnız eğitim indislerinde çalıştı.](benchmark.py) |
| 2.4 | P0 | Model optimizasyonu ve eşik belirleme işlemlerinde test verisinin kullanılmadığını doğrulanası. | Tamam | [Bu kıyasta sabit ayarlar ve sadece doğrulama F1 eşiği kullanıldı. Eski testlerin daha önce görülmesi nedeniyle bağımsız doğrulama iddiası yok.](validate.py) |
| 2.5 | P0 | Tüm modeller için ortak ve tekrarlanabilir deney protokolü oluşturulması. | Tamam | [Ortak katlar ve tohumlar, 26 yapılandırma, 260 değerlendirme.](tables/all_folds.csv) |
| 3.1 | P0 | Mevcut LSTM girdi boyutlarını ve reshape işlemini incelenerek netleştirilimesi. | Tamam | [Eski runner ve formal_runtime_config içinde tek satırda 18/3 = 6 grup.](paper_notes.md) |
| 3.2 | P0 | 18 sensör özelliğinin zamansal olmayan gruplara ayrılıp ayrılmadığını doğrulanaması. | Tamam | [Eski 6×3 dizisi eşzamanlı sensörleri grupluyor.](methods.md) |
| 3.3 | P0 | Gerekliyse sliding window ile gerçek zamansal LSTM girdisi oluşturulmalı. | Tamam | [16×18 geçmiş penceresi, çevrim başında soldan ilk değerle doldurma, her gecikme sınandı.](audit.py) |
| 3.4 | P0 | Güncellenen LSTM modelinin performansını değerlendirmeli. | Tamam | [LSTM skorları iki modda yeniden üretildi. Eski revizyondaki 10 katla birebir aynı.](verified/replay.csv) |
| 4.1 | P1 | SMOTE ile üretilen sentetik örneklerin fiziksel sensör ilişkilerine uygunluğunu incelenmesi. | Kısmi | [Farklı pozitif aralıklar ve türetilmiş özellik tutarlılığı incelendi. Ham fiziksel geçerlilik ispatlanamadı.](../phase/README.md) |
| 4.2 | P1 | Akım, gerilim, güç ve çalışma fazları arasındaki ilişkileri kontrol edilmesi. | Kısmi | [Hareket fazı incelendi. Kalibre akım ve toleranslar olmadığı için elektriksel doğrulama yapılamıyor.](paper_notes.md) |
| 4.3 | P1 | Original imbalanced data, Random Oversampling, Class Weighting ve Conventional SMOTE yaklaşımlarını karşılaştırmalı. | Tamam | [Dengesiz, fazla örnekleme, ağırlık, SMOTE ve alt örnekleme karşılaştırıldı.](tables/comparison.csv) |
| 4.4 | P1 | Çalışma fazına veya zamansal yapıya duyarlı uygun bir veri artırma yöntemiyle karşılaştırılması. Burada difüzyon araştırması yapılmalı. | Tamam | [Gözlenen kesintisiz aralıklar tekrar örneklendi. Diffusion-TS araştırma notu var, difüzyon eğitimi yapılmadı.](methods.md) |
| 5.1 | P1 | XGBoost, LightGBM ve CatBoost modellerini entegre edilmeli. | Tamam | [Üç güçlendirilmiş ağaç ailesi aynı katlarda çalıştı.](tables/comparison.csv) |
| 5.2 | P1 | Isolation Forest, One-Class SVM, Local Outlier Factor (LOF) ve Autoencoder modellerini entegre edilebilir. | Tamam | [Dört normal eğitimli yöntem eklendi ve yeniden ölçüldü.](benchmark.py) |
| 5.3 | P1 | LOF modelini görülmemiş test verisini değerlendirecek şekilde yapılandırması. | Tamam | [LOF novelty=True ile eğitim dışı örneklerde puanlandı.](benchmark.py) |
| 5.4 | P1 | Autoencoder modelini yalnızca normal eğitim verileriyle eğitilmesi. | Tamam | [Otoenkoder ve ölçekleyici yalnız normal eğitim verisi kullandı.](validate.py) |
| 5.5 | P1 | Mevcut ve yeni modelleri aynı deney protokolü altında karşılaştırılması. | Tamam | [Klasik, normal eğitimli ve zamansal aileler ortak katlarda. Eski mimarilerin uyarlama sınırları yöntem notunda.](networks.py) |
| 5.6 | P1 | Accuracy, Precision, Recall, F1-score, AUROC, AUPRC ve çalışma sürelerini raporlanması. | Tamam | [Accuracy, precision, recall, F1, FPR, AUROC, AP, trapez AUPRC ve süreler dahil.](tables/comparison.csv) |
| 6.1 | P1 | İki eşik değerinin belirlenme yöntemini doğrulanaması. | Kısmi | [0,2 ve 0,8 kod varsayılanı. İlk seçim deneyi belgelenmemiş. Arşiv eşik taraması mevcut.](publication/table16.csv) |
| 6.2 | P1 | Review Load ve Review Reduction formüllerini kontrol edilmesi. | Tamam | [Yük ve azalma iki kayıt için sayılardan yeniden hesaplandı.](audit/workload.csv) |
| 6.3 | P1 | Table 11 ve Table 20 arasındaki %76 ve %86,48 tutarsızlığının kaynağının belirlenmesi. | Tamam | [PDF’de Tablo 8 ve 16. İkili tahmin ve üçlü yönlendirme farkı sayısal olarak çözüldü.](paper_notes.md) |
| 6.4 | P1 | Gerekirse hesaplamaların ve tabloların güncellenmesi. | Tamam | [Düzeltilmiş tablolar ve makaleye aktarılacak metin hazır. Gönderilen PDF değiştirilmedi.](publication/table8.csv) |
| 7.1 | P2 | İşlemci modeli, çekirdek sayısı, RAM ve ağ konfigürasyonunu belgelenecek. | Tamam | [Yeni test donanımı ve ağ kapsamı kaydedildi. Eski çalıştırmaya atfedilmemeli.](README.md) |
| 7.2 | P2 | Kafka ve Spark sürümlerini, worker/executor konfigürasyonlarını raporlanacak. | Tamam | [Arşiv ve yerel kontrol ortamları ayrı raporlandı.](README.md) |
| 7.3 | P2 | Artan veri akış hızları altında yük testi gerçekleştirilecek. | Tamam | [Gerçek yerel Kafka ve Spark Core ile 100, 500, 2000 kayıt/sn denendi.](probe4/summary.csv) |
| 7.4 | P2 | Basit, dağıtık olmayan bir Python uygulamasıyla karşılaştırma yapılacak. | Tamam | [Aynı RF ağırlıklarıyla tek süreçli Python kıyası. Skor eşitliği doğrulandı.](load_test.py) |
| 7.5 | P2 | Latency, throughput, consumer lag ve kaynak tüketimini raporlanacak. | Tamam | [Gecikme, gerçekleşen hız, poll sonrası gecikmiş kayıt, süreç CPU ve JVM bellek örnekleri. Küme ölçümü yok.](probe4/summary.csv) |
| 8.1 | P2 | BLO, BHR, BHL ve BRU kısaltmalarının gerçek karşılıklarının doğrulanması. | Kısmi | [Bantların görevi ve konumu doğrulandı. Harflerin Almanca açılımı için resmi sözlük yok.](paper_notes.md) |
| 8.2 | P2 | I_w_BLO_Weg değişkeninin etiket doğruluğunun kontrol edilmesi. | Tamam | [Weg konum/mesafe kanalı olarak literatürle eşleştirildi. Birim doğrulanmadı. Altı alan için düzeltme önerildi.](paper_notes.md) |
| 8.3 | P2 | Figure 2’deki çalışma modları, renkler ve sayıların teknik anlamlarının açıklanması. | Tamam | [Şekil 2 renkleri, referansları ve Şekil 3’teki 1–4 ile 1–3 aşamaları açıklandı.](paper_notes.md) |
| 8.4 | P2 | Deneysel grafikleri okunabilir eksen, lejant ve yazı boyutlarıyla yeniden oluşturulmalı. | Tamam | [Yedi yeni PDF/SVG ve iki deney grafiği üretildi. Nihai dizgiye yerleştirme bekliyor.](publication/fig1.pdf) |
| 8.5 | P2 | Güncellenen kodları, konfigürasyonları ve ham sonuçların tamamlanması. | Tamam | [Kod, sürümler, ham skorlar ve çalıştırma yönergesi ayrı klasörde.](README.md) |
