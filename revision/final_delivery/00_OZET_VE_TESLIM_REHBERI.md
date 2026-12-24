# EffiTrack — Nihai Teknik Revizyon Teslim Rehberi

**Tarih:** 24 Aralık 2026  
**Depo / Çalışma Dalı:** `research/hrss-final-delivery` (temel `main` ve `research/hrss-label-sensitivity` dalları ve özgün dosyalar değiştirilmeden korunmuştur)  
**Kontrol Listesi Durumu:** **34 / 39 madde Tamamlandı (`☑`)**, **5 / 39 madde Kısmi (`☐`)** — dış veri sağlayıcı veya arşiv dışı kaynak gerektiren 5 madde (`1.2, 4.1, 4.2, 6.1, 8.1`) özgün belgedeki *"varsayımla doldurulmamalıdır"* kuralı gereği dürüstçe `Kısmi` bırakılmıştır.

---

## 1. Klasör Yapısı ve İçerik Rehberi

| Klasör / Dosya | İçerik Özeti | Kime / Ne İçin? |
|---|---|---|
| `00_OZET_VE_TESLIM_REHBERI.md` | Bu ana rehber; tüm bulguların ve dürüst sınırların özeti | Seda Hoca + ekip arkadaşı |
| `00_HOCAYA_MESAJ_TASLAGI.txt` | Gönderime hazır kısa Türkçe özet mesaj (WhatsApp / e-posta) | Hızlı paylaşım |
| `01_Checklist/` | İşaretli Word kontrol listesi (`*_Tamamlanan.docx`, 34☑ / 5☐), güncellenmiş 39 maddelik `checklist_final.md` ve `paper_notes.md` (PDF sayfa/tablo düzeltmeleri) | Kontrol listesi takibi & makale düzeltmeleri |
| `02_Baseline_ve_Protokol/` | P0 bölme denetimi (`p0.csv`, `isolation.csv`), Tablo 3 doğrulaması (`table3.csv`), 26 model × 10 kat (`comparison.csv`, `all_folds.csv`), düzeltilmiş Tablo 8/16 (`table8.csv`, `table16.csv`, `workload.csv`) ve İngilizce yöntem metni (`methods.md`) | Hakem 1 & Hakem 3 temel deneyler |
| `03_Kafka_Spark_Yuk_Testi/` | Yerel Kafka 3.9.1 + Spark Core 3.5.5 ve tek süreçli Python yük testi (`summary.csv`) ile donanım/yapılandırma özeti (`donanim_ve_yuk_testi_ozeti.md`) | Hakem 1 (R1.1, R1.4) |
| `04_Difuzyon_ve_Fizik_Kaybi/` | **Yeni nihai deney:** RTX 5070 üzerinde 3 tohum × 10 kat türevlenebilir `PhysicsSensorLoss` (DGOT & Kantil TabDDPM, 120 GPU eğitimi, 360 sınıflandırıcı), yalnızca doğrulama verisiyle seçilen `guard0.8` entegrasyonu, `tables/table1..4.{csv,md,tex}`, `reports/*`, `verify_report.json` ve önceki iki turun özetleri (`onceki_turlar/`) | Hakem 3 (R3.4, difüzyon, fizik tutarlılığı, kararlılık) |
| `05_Grafikler/` | Yeniden çizilmiş 7 yayın grafiği (`fig1..7.pdf/.svg`) + temel, regresyon ve ray karşılaştırma grafikleri (`.pdf`/`.png`) | Makale dizgisi (R1 Minor, R3.3) |
| `06_Hakem_Yanitlari_ve_Makale_Metinleri/` | Hakem yanıt taslakları (`RESPONSE.md`, `evidence_reviewer3.md`, `evidence_provider.md`) ve makaleye aktarılabilir İngilizce metinler (`checklist_methods.md`, `sensitivity_manuscript.md`, `dual_manuscript.md`, `physics_loss_manuscript.md`) + `00_INDEKS.md` | Makale revizyonu & yanıt mektubu |
| `manifest.json` | Paket içindeki tüm dosyaların göreli yolu, bayt boyutu ve SHA-256 doğrulama özeti | Bütünlük denetimi |

---

## 2. Başlıca Doğrulanmış Teknik Bulgular

1. **Veri Sızıntısı ve Çevrim Ayrımı (P0 — Madde 1.1–2.5):**
   - Eski rastgele bölmede Standart modda 98–104, Optimize modda 109–111 kesintisiz pozitif aralık eğitim ile test arasında ortaktı (`02_Baseline_ve_Protokol/isolation.csv`).
   - 5-katlı çevrim-gruplu (`GroupKFold`) ayrık protokole geçildiğinde temel RF ortalama F1 değeri Standartta `%93,17 → %42,33`, Optimize modda `%93,05 → %41,21` düzeyine indi (`p0.csv`).
   - Gerçek zamansal `16×18` geçmiş pencereli LSTM ortalama F1 değerleri Standart `%43,32`, Optimize `%35,61` olarak yeniden üretildi.

2. **Üç Bantlı İnceleme Yükü Tutarsızlığı (P1 — Madde 6.1–6.4):**
   - Gönderilen PDF’de Tablo 8’deki `%76,04 / %77,18` oranı ikili karar varsayımına, Tablo 16’daki `%86,48` inceleme yükü (`%13,52` azalma; canlı kayıtta `%88,90` yük / `%11,10` azalma) ise üç bantlı (`0,2 / 0,8`) canlı politikaya aittir (`table8.csv`, `table16.csv`, `workload.csv`). Özet/sonuç bölümündeki *"%75 üzeri inceleme azalması"* iddiasının çıkarılması önerilmektedir.

3. **Yerel Kafka–Spark vs. Tek Süreçli Python Yük Testi (P2 — Madde 7.1–7.5):**
   - 100, 500 ve 2.000 kayıt/sn hedeflerinde aynı RF ağırlıklarıyla 13.000 kayıtta birebir skor eşitliği doğrulandı. Kısa tek-düğüm testlerinde tek süreçli Python daha düşük p95 gecikme (`101–110 ms` vs. `237–252 ms`) ve daha yüksek gerçekleşen hız (`1.972,6` vs. `1.747,2 kayıt/sn`) verdi (`03_Kafka_Spark_Yuk_Testi/summary.csv`).

4. **Türevlenebilir Fizik Kayıplı Difüzyon ve Çok Tohumlu Kararlılık (Madde 4.4 & Hakem 3):**
   - NVIDIA GeForce RTX 5070 Laptop GPU (`torch 2.9.1+cu128`) üzerinde 3 bağımsız tohum × 10 kat ile toplam **120 GPU üretici eğitimi** (60 DGOT, 1.280 adım; 60 Kantil TabDDPM, 4.096 adım) ve **360 ağaç sınıflandırıcı** değerlendirildi; tüm sonuçlar `verify.py` tarafından `1e-12` hassasiyetiyle bağımsız doğrulandı (`04_Difuzyon_ve_Fizik_Kaybi/verification/verify_report.json`).
   - **Fiziksel tutarlılık (üretim sonrası donör kopyalaması olmadan):** `dgot_phys`, 3 tohum ortalamasında `corr_mae` değerini **%71,3** (`0,2766 → 0,0795`), `hr_hl_corr_mae` değerini **%79,0** (`0,2761 → 0,0581`), `pv_residual_mae` değerini **%69,1** (`0,6439 → 0,1989`), `pv_manifold_dist` değerini **%70,6** (`0,1502 → 0,0442`) ve `wasserstein_pos` değerini **%62,2** (`0,2045 → 0,0773`) düşürdü; üstelik `%100,00` benzersiz satır ve `%0,00` kopyalama oranını korudu (önceki post-hoc projeksiyon benzersizliği `%48,26`’ya düşürmüştü). `tabddpm_phys` eğitim içi `x0_hat` fizik kaybını yarıya indirdi (`1,951 → 0,460`), Standart `unseen_pair_pos` (`%54,16 → %50,99`) ve 10 kat genelinde `unseen_rails_pos` (`%95,00 → %90,05`) değerlerini iyileştirdi ve çok tohumlu F1 standart sapmasını keskin biçimde daralttı (`±0,98 → ±0,09` Standart; `±1,15 → ±0,46` Optimize), ancak 64 adımlı kırpılmamış stokastik DDPM örneklemesi gizli uzay kuyruk kayması biriktirdiği için örnekleme sonrası `corr_mae` (`0,2623 → 0,2817`) DGOT kadar düşmedi.
   - **SMOTE’a göre çok tohumlu tekil F1 (5.000 eşleştirilmiş çevrim bootstrap):** Optimize modda 4 difüzyon kolunun tamamı SMOTE’u istatistiksel olarak anlamlı biçimde geçti (`tabddpm_base +2,39 puan [+1,14, +3,70]`, `tabddpm_phys +2,19 puan [+0,80, +3,62]`, `dgot_base +1,29 puan [+0,22, +2,39]`, `dgot_phys +1,09 puan [+0,12, +2,14]`). Tekil tablosal FPR `%53,71–%59,24` olduğundan tek başına alarm dedektörü olarak uygun değildir.
   - **Yalnızca doğrulama verisiyle `guard0.8` entegrasyonu (sıfır test sızıntısı):** Doğrulama katlarında LOCO ile test görmeden kilitlenen tek birleşik politika (`tabddpm_phys__ens + min_k1_m0.08_both`), **dört mod × etiket rejiminde de en yüksek kat FPR < %1,00** hedefini sağladı: Standart `%92,79` (`s=0`, FPR `%0,466`, `0/0`) / `%91,89` (`s=1`, FPR `%0,605`, `0/0`), Optimize **`%89,64`** (`s=0`, FPR `%0,811`, `17/8`, birleştirilmiş ΔF1 `+0,142 puan [−0,161, +0,551]`) / **`%88,40`** (`s=1`, FPR `%0,908`, `18/7`, `+0,169 puan [−0,155, +0,616]`).

---

## 3. Açık ve Dürüst Sınırlar

- **5 Kısmi madde (`1.2, 4.1, 4.2, 6.1, 8.1`):** Arıza enjeksiyon/etiketleme tutanakları, kalibre akım (`I`) ve elektriksel toleranslar, ilk `0,2 / 0,8` eşik kalibrasyon kayıtları ve resmî Almanca bant kısaltma sözlüğü veri sağlayıcıdan veya özgün geliştirme arşivinden temin edilmeden bu 5 madde "tamamlandı" olarak işaretlenmemiştir.
- **Bağımsız dış doğrulama gereksinimi:** Optimize mod kaskad F1 güven aralıkları sıfırı içerir, güç çevrimi recall’ı (`%83,27 / %81,89` Standart, `%87,89 / %85,46` Optimize) değişmemiştir ve HRSS çevrimleri önceki turlarda defalarca incelendiği için üretim onayı öncesi yeni görülmemiş çevrimlerde dış doğrulama şarttır.
- **Dönüşümlü kat ayrımı şeffaflığı:** `unified` ve `per_mode` seçimleri hiçbir test tahminine/etiketine erişmese de 5-katlı dönüşümlü `GroupKFold` nedeniyle doğrulama birleşimi çevrim kimliği açısından test katlarıyla (farklı kat modelleri üzerinden) örtüşür; sıfır çevrim örtüşmeli `fold_local` sonucu (`Standart GEÇTİ %0,466/%0,605`, `Optimize KALDI %1,154/%1,252`) bu nedenle açıkça birlikte raporlanmıştır.
