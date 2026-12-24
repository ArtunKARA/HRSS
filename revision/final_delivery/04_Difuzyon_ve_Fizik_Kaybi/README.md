# EffiTrack | Türevlenebilir Fizik Kayıplı Difüzyon ve Çok Tohumlu Doğrulama Sonuçları

**Karar.** Mevcut `guard0.8` alarm sistemi korunmaya devam eder. Türevlenebilir fizik sensör kaybı (`PhysicsSensorLoss`), **DGOT** tarafında üretim sonrası donör projeksiyonu olmadan sürekli fiziksel ve korelasyon hatalarını **%62–79** oranında düşürürken **%100 benzersiz satır** ve **%0 kopyalama** oranını korudu. **Kantil TabDDPM** tarafında eğitim içi `x0_hat` fizik kaybı yarıya indi (`1,951 → 0,460`), çok tohumlu F1 varyansı keskin biçimde daraldı ve üç tohumlu fizik kayıplı topluluk üzerinden **yalnızca doğrulama verisiyle (test görmeden)** seçilen tek bir birleşik entegrasyon politikası (`tabddpm_phys__ens + min_k1_m0.08_both`), her iki çalışma modunda ve her iki etiket düzeninde (`shift=0` ve `shift=1`) **en yüksek kat FPR < %1,00** sınırını sağladı. Bununla birlikte optimize moddaki birleştirilmiş F1 artışının %95 bootstrap aralığı sıfırı içerir, güç alt türü recall değeri değişmemiştir ve aynı HRSS çevrimleri daha önce incelendiği için üretim ortamına alım öncesi bağımsız yeni çevrimlerde doğrulama gereklidir.

## 1. Çok Tohumlu Tekil Sınıflandırıcı Karşılaştırması

NVIDIA GeForce RTX 5070 Laptop GPU (`torch 2.9.1+cu128`) üzerinde **3 bağımsız tohum** (`seed_id ∈ {0, 1, 2}`), **10 çevrim-gruplu kat** (5 Standart + 5 Optimize) ve **2 varyant** (`base` ve `phys`) ile toplam **120 üretici eğitimi** (60 DGOT, 1.280 güncelleme, 765,5 sn; 60 Kantil TabDDPM, 4.096 güncelleme, 984,1 sn) ve CPU üzerinde **360 ağaç sınıflandırıcı** (RF, XGBoost, LightGBM, 100 ağaç) değerlendirildi. Tüm değerler her tohumda 5 kat × 3 sınıflandırıcı ortalamasının 3 tohum üzerinden `ortalama ± standart sapma` özetidir.

| Yöntem | Bütçe / Tohum | Standart F1 | Optimize F1 | Standart AP | Optimize AP | Standart FPR | Optimize FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| Artırmasız (`none`) | Sabit (CPU) | %41,97 | %39,78 | %35,78 | %34,50 | %58,54 | %55,79 |
| Azaltma (`under`) | 1 tohum | %40,77 | %40,09 | %32,96 | %34,39 | %65,79 | %58,35 |
| Tekrarlama (`over`) | 1 tohum | %41,49 | %39,81 | %35,13 | %33,92 | %64,85 | %60,50 |
| Pozitif blok (`blocks`) | 1 tohum | %41,56 | %39,40 | %36,50 | %33,46 | %61,71 | %58,40 |
| SMOTE | 1 tohum | %41,01 | %38,58 | %34,44 | %32,87 | %59,33 | %56,49 |
| Diffusion-TS (satırlar) | 1 tohum / 256 | %41,64 | %38,66 | %35,25 | %35,94 | %57,91 | %56,62 |
| DGOT Önceki Kısıtlı (post-hoc) | 1 tohum / 1.280 | %41,62 | %39,59 | %34,74 | %35,38 | %58,92 | %54,72 |
| TabDDPM-Q Önceki Kısıtlı (post-hoc) | 1 tohum / 4.096 | %41,78 | %39,81 | %37,55 | %35,34 | %53,50 | %55,50 |
| **DGOT Temel (`dgot_base`)** | **3 tohum / 1.280** | %41,55 ± 0,13 | %39,87 ± 0,31 | %35,53 ± 0,39 | %35,72 ± 0,23 | %59,24 ± 0,96 | %57,15 ± 1,17 |
| **DGOT Fizik Kayıplı (`dgot_phys`)** | **3 tohum / 1.280** | **%41,99 ± 0,17** | %39,71 ± 0,44 | %35,45 ± 1,20 | %35,36 ± 0,14 | %58,42 ± 0,48 | %58,69 ± 0,32 |
| **TabDDPM-Q Temel (`tabddpm_base`)** | **3 tohum / 4.096** | %41,91 ± 0,98 | **%40,74 ± 1,15** | %37,99 ± 1,00 | **%37,41 ± 0,40** | %54,14 ± 1,61 | %53,71 ± 2,67 |
| **TabDDPM-Q Fizik Kayıplı (`tabddpm_phys`)** | **3 tohum / 4.096** | %41,46 ± 0,09 | %40,50 ± 0,46 | **%38,60 ± 0,31** | %37,35 ± 0,88 | %55,95 ± 1,07 | %55,62 ± 3,95 |

**Tekil sınıflandırıcı bootstrap (5.000 eşleştirilmiş çevrim örneklemesi, 3 tohum ortalaması):**
- **Optimize modda** dört çok tohumlu difüzyon kolunun tamamı SMOTE’u istatistiksel olarak anlamlı biçimde geçti (%95 aralıklar sıfırın üzerinde): `tabddpm_base` `+2,39 puan [+1,14, +3,70]`, `tabddpm_phys` `+2,19 puan [+0,80, +3,62]`, `dgot_base` `+1,29 puan [+0,22, +2,39]`, `dgot_phys` `+1,09 puan [+0,12, +2,14]`. Artırmasız eğitime göre yalnızca `tabddpm_base` aralığı sıfırı dışladı (`+1,03 puan [+0,18, +1,87]`; `tabddpm_phys` `+0,82 puan [-0,30, +1,87]`).
- **Standart modda** SMOTE’a karşı 3 tohum ortalaması pozitif (`+0,64` ile `+1,24 puan`) olmakla birlikte tüm %95 aralıklar sıfırı içerdi.
- Doğrudan `phys` ile `base` karşılaştırmalarında iki modda da %95 aralıklar sıfırı içerdi (`dgot_phys − dgot_base`: Standart `+0,37 [-0,12, +0,89]`, Optimize `−0,20 [-0,78, +0,41]`; `tabddpm_phys − tabddpm_base`: Standart `−0,59 [-1,38, +0,21]`, Optimize `−0,20 [-1,05, +0,56]`).
- Tekil tablosal FPR tüm kollarda `%53,71–%59,24` bandında kaldı; zaman bağlamı olmayan bu sınıflandırıcılar tek başına alarm sistemi olarak uygun değildir.

## 2. Üretim İçi Fiziksel Tutarlılık ve Çeşitlilik

Eğitim içi `PhysicsSensorLoss` 30/30 koşuda düzenli biçimde düştü: `dgot_phys` `1,811 → 0,298` (tanısal `dgot_base` `9,123 → 7,153`), `tabddpm_phys` `1,951 → 0,460` (tanısal `tabddpm_base` `1,645 → 0,878`). Aşağıda 10 kat ortalamasının 3 tohum üzerinden özeti ve önceki üretim sonrası kısıtlı (`post-hoc`) kollarla kıyaslaması yer alır.

| Yöntem | Görülmemiş P-V (Poz) | Korelasyon MAE | HR-HL Kor. MAE | P-V Artık MAE | P-V Manifold Uz. | Wasserstein | Benzersiz | Birebir Kopya |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SMOTE (pilot) | %25,50 (tüm tr) | 0,0075 | — | — | — | 0,0047 | %57,74 | %52,53 |
| Diffusion-TS (pilot) | %85,50 (tüm tr) | 0,0984 | — | — | — | 0,0651 | %100,00 | %0,00 |
| DGOT Önceki Temel (1 tohum) | %91,89 | 0,2763 | 0,2824 | 0,6185 | 0,1482 | 0,2254 | %100,00 | %0,00 |
| DGOT Önceki Kısıtlı (post-hoc) | %0,00 | 0,2421 | 0,2466 | 0,3009 | 0,0000 | 0,2026 | %48,26 | %0,30 |
| TabDDPM-Q Önceki Temel (1 tohum) | %53,16 | 0,2914 | 0,1951 | 1,1005 | 0,2943 | 0,1786 | %93,69 | %0,00 |
| TabDDPM-Q Önceki Kısıtlı (post-hoc) | %0,00 | 0,1867 | 0,1579 | 0,4327 | 0,0000 | 0,1206 | %51,76 | %5,51 |
| **DGOT Temel (3 tohum)** | %89,76 ± 1,86 | 0,2766 ± 0,0161 | 0,2761 ± 0,0104 | 0,6439 ± 0,0262 | 0,1502 ± 0,0126 | 0,2045 ± 0,0025 | %100,00 | %0,00 |
| **DGOT Fizik Kayıplı (3 tohum)** | %92,77 ± 0,42 | **0,0795 ± 0,0088** | **0,0581 ± 0,0069** | **0,1989 ± 0,0115** | **0,0442 ± 0,0022** | **0,0773 ± 0,0021** | **%100,00** | **%0,00** |
| **TabDDPM-Q Temel (3 tohum)** | %56,58 ± 2,64 | 0,2623 ± 0,0080 | 0,1921 ± 0,0154 | 1,1072 ± 0,0130 | 0,2849 ± 0,0175 | 0,1676 ± 0,0090 | %96,40 ± 1,05 | %0,00 |
| **TabDDPM-Q Fizik Kayıplı (3 tohum)** | **%55,66 ± 4,54** | 0,2817 ± 0,0152 | 0,2071 ± 0,0333 | 1,1873 ± 0,1994 | 0,3089 ± 0,0666 | 0,1869 ± 0,0156 | %93,69 ± 2,00 | %0,00 |

**Dürüst değerlendirme:**
- `dgot_phys`, 4 adımlı birim-uzay üretimi sayesinde fizik kaybını doğrudan örnekleme dağılımına aktardı: korelasyon MAE **%71,3**, HR-HL ray korelasyon MAE **%79,0**, güç-gerilim artık MAE **%69,1**, sürekli P-V manifold uzaklığı **%70,6** ve Wasserstein uzaklığı **%62,2** azaldı — üstelik çeşitlilik kaybı olmadan (`%100` benzersiz, `%0` kopya). Buna karşılık ayrık tam sayı çifti eşleşmesi (`unseen_pair_pos`) `%92,77` olarak kaldı; çünkü sürekli fizik kaybı örnekleri fiziksel manifoldun çok yakınına (`0,0442`) çeker ancak ayrık tam sayı donör satırlara sert biçimde yapıştırmaz.
- `tabddpm_phys`, eğitimdeki `x0_hat` fizik kaybını yarıya indirmesine ve Standart modda `unseen_pair_pos` (`%54,16 → %50,99`) ile 10 kat genelinde `unseen_rails_pos` (`%95,00 → %90,05`; Standart modda `%94,79 → %88,62`) değerlerini iyileştirmesine karşın, 64 adımlı kırpılmamış stokastik DDPM örneklemesi kantil-normal gizli uzayda kuyruk kayması biriktirdiği için örnekleme sonrası sürekli `corr_mae` / `pv_residual_mae` değerlerinde DGOT kadar güçlü düşüş göstermedi. Bununla birlikte çok tohumlu sınıflandırıcı kararlılığını (Standart F1 std `±0,98 → ±0,09`, Optimize F1 std `±1,15 → ±0,46`) belirgin biçimde iyileştirdi.

## 3. Yalnızca Doğrulama Verisiyle Seçilen `guard0.8` Alarm Entegrasyonu

Önceki turda test sonuçlarını gördükten sonra farklı modlar için farklı üretici seçmek keşifseldi ve hiçbir yöntem tek başına her iki modda da `< %1,00` FPR sınırını sağlamamıştı. Bu turda test verisine **hiç erişmeden**, yalnızca doğrulama katları (`va`) üzerinde **Çevrim-Dışı Bırakma (LOCO)** çapraz doğrulaması ve önceden dondurulmuş güvenlik kısıtlarıyla (`val_max_fpr ≤ %0,90`, `val_max_extra_fpr ≤ %0,15`, her iki etiket kaydırmasında azalmayan doğrulama F1) politika seçimi kilitlendi (`reports/selected_policies.json`) ve test üzerinde tek seferde değerlendirildi.

| Mod | Etiket | Sistem | Ort. F1 | Birleştirilmiş ΔF1 (puan, %95 CI) | En yüksek FPR | FPR < %1 | Güç recall | Ek TP / FP |
|---|---|---|---:|---|---:|:---:|---:|---:|
| Standart | Özgün (`s=0`) | `guard0.8` Temel | %92,79 | 0,000 (ref) | %0,466 | GEÇTİ | %83,27 | 0 / 0 |
| Standart | Özgün (`s=0`) | **Doğrulama-Seçili Birleşik (`tabddpm_phys__ens`)** | %92,79 | +0,000 [+0,000, +0,000] | **%0,466** | **GEÇTİ** | %83,27 | 0 / 0 |
| Standart | Özgün (`s=0`) | Doğrulama-Seçili Mod Bazlı (`tabddpm_base__ens`) | %93,00 | +0,204 [+0,000, +0,491] | %0,466 | GEÇTİ | %83,27 | 23 / 3 |
| Standart | Özgün (`s=0`) | Doğrulama-Seçili Kat-Yerel (sıfır örtüşme) | %92,87 | +0,080 [+0,000, +0,279] | %0,466 | GEÇTİ | %83,27 | 8 / 0 |
| Standart | Özgün (`s=0`) | `tabddpm_phys__ens` Mod Bazlı Kural | %93,12 | +0,265 [+0,055, +0,585] | %0,466 | GEÇTİ | %83,27 | 30 / 4 |
| Standart | Özgün (`s=0`) | `tabddpm_phys__ens` Eski Kural (`max val`) | %93,18 | +0,336 [+0,067, +0,702] | %0,466 | GEÇTİ | %83,27 | 38 / 5 |
| Standart | Kaydırılmış (`s=1`) | `guard0.8` Temel | %91,89 | 0,000 (ref) | %0,605 | GEÇTİ | %81,89 | 0 / 0 |
| Standart | Kaydırılmış (`s=1`) | **Doğrulama-Seçili Birleşik (`tabddpm_phys__ens`)** | %91,89 | +0,000 [+0,000, +0,000] | **%0,605** | **GEÇTİ** | %81,89 | 0 / 0 |
| Standart | Kaydırılmış (`s=1`) | Doğrulama-Seçili Mod Bazlı (`tabddpm_base__ens`) | %92,16 | +0,261 [+0,000, +0,629] | %0,605 | GEÇTİ | %81,89 | 26 / 0 |
| Standart | Kaydırılmış (`s=1`) | Doğrulama-Seçili Kat-Yerel (sıfır örtüşme) | %91,97 | +0,080 [+0,000, +0,280] | %0,605 | GEÇTİ | %81,89 | 8 / 0 |
| Standart | Kaydırılmış (`s=1`) | `tabddpm_phys__ens` Mod Bazlı Kural | %92,31 | +0,341 [+0,072, +0,750] | %0,605 | GEÇTİ | %81,89 | 34 / 0 |
| Standart | Kaydırılmış (`s=1`) | `tabddpm_phys__ens` Eski Kural (`max val`) | %92,39 | +0,431 [+0,086, +0,898] | %0,605 | GEÇTİ | %81,89 | 43 / 0 |
| Optimize | Özgün (`s=0`) | `guard0.8` Temel | %89,44 | 0,000 (ref) | %0,597 | GEÇTİ | %87,89 | 0 / 0 |
| Optimize | Özgün (`s=0`) | **Doğrulama-Seçili Birleşik (`tabddpm_phys__ens`)** | **%89,64** | +0,142 [−0,161, +0,551] | **%0,811** | **GEÇTİ** | %87,89 | 17 / 8 |
| Optimize | Özgün (`s=0`) | Doğrulama-Seçili Mod Bazlı (`dgot_base__ens`) | %89,45 | +0,013 [−0,286, +0,344] | %0,874 | GEÇTİ | %87,89 | 9 / 10 |
| Optimize | Özgün (`s=0`) | Doğrulama-Seçili Kat-Yerel (sıfır örtüşme) | %89,33 | −0,129 [−0,664, +0,363] | **%1,154** | KALDI | %87,89 | 17 / 33 |
| Optimize | Özgün (`s=0`) | `tabddpm_phys__ens` Eski Kural (`max val`) | %89,96 | +0,432 [−0,066, +1,066] | %0,998 | GEÇTİ | %87,89 | 50 / 22 |
| Optimize | Kaydırılmış (`s=1`) | `guard0.8` Temel | %88,15 | 0,000 (ref) | %0,848 | GEÇTİ | %85,46 | 0 / 0 |
| Optimize | Kaydırılmış (`s=1`) | **Doğrulama-Seçili Birleşik (`tabddpm_phys__ens`)** | **%88,40** | +0,169 [−0,155, +0,616] | **%0,908** | **GEÇTİ** | %85,46 | 18 / 7 |
| Optimize | Kaydırılmış (`s=1`) | Doğrulama-Seçili Mod Bazlı (`dgot_base__ens`) | %88,17 | +0,015 [−0,278, +0,346] | **%1,002** | KALDI | %85,46 | 9 / 10 |
| Optimize | Kaydırılmış (`s=1`) | Doğrulama-Seçili Kat-Yerel (sıfır örtüşme) | %88,11 | −0,072 [−0,607, +0,453] | **%1,252** | KALDI | %85,46 | 19 / 31 |
| Optimize | Kaydırılmış (`s=1`) | `tabddpm_phys__ens` Eski Kural (`max val`) | %88,86 | +0,584 [+0,015, +1,339] | **%1,064** | KALDI | %85,46 | 56 / 16 |

## 4. İstatistik, Kapsam Ayrımı ve Sınırlamalar

- **Birleşik seçim (`val_sel_ens_unified`):** Tüm 10 doğrulama katında aynı anda seçilen tek politika `tabddpm_phys__ens + min_k1_m0.08_both` (3 sınıflandırıcı minimum olasılığı > her iki etiket düzeninde doğrulama negatifi maksimumu + 0,08 güvenlik payı) oldu ve dört rejimde de `< %1,00` FPR hedefini sağladı (`%0,466`, `%0,605`, `%0,811`, `%0,908`). Tekil tohumlarda `tabddpm_phys__seed{0,1,2}__val_unified` 3/3 tohumda, tüm havuzdan tekil tohum birleşik seçimi (`val_sel_seed{0,1,2}_unified`) ise 2/3 tohumda (tohum 1 ve 2) hedefi sağladı.
- **Dönüşümlü 5-katlı ayrım şeffaflığı:** 5-katlı dönüşümlü `GroupKFold` düzeninde (`va_i = folds[(i+1)%5]`, `te_i = folds[i]`), her katın modeli kendi `te_i` verisini hiç görmese de 5 doğrulama katının birleşimi çevrim kimlikleri bakımından 5 test katının birleşimine eşittir. Bu nedenle kat-içi sıfır çevrim örtüşmeli `fold_local` seçimi ayrıca raporlandı: `fold_local` Standart modda iki kaydırmada da geçti (`%0,466` / `%0,605`, `8/0` ek TP/FP), ancak Optimize modda tek bir 22 çevrimlik doğrulama katında 150 aday tarandığında seçim varyansı nedeniyle `%1,154` / `%1,252` ile sınırı aştı.
- **Sınırlamalar:** Optimize moddaki F1 kazanımının %95 bootstrap aralığı sıfırı içerir; güç çevrimi recall’ı tüm doğrulama-seçili topluluk politikalarında değişmemiştir (`%83,27 / %81,89` Standart, `%87,89 / %85,46` Optimize). Nihai üretim kararı için daha önce hiç incelenmemiş bağımsız HRSS çevrimlerinde dış doğrulama gereklidir.

[Protokol](protocol.md) · [Yöntem ve Tekrar](METHODS.md) · [Makale ve Hakem 3 Metni](manuscript.md) · [Tablo 1](tables/table1_standalone_comparison.md) · [Tablo 2](tables/table2_synthetic_quality.md) · [Tablo 3](tables/table3_guard08_cascade.md) · [Tablo 4](tables/table4_multiseed_stability.md) · [Kilitli Seçimler](reports/selected_policies.json) · [Kaskad Özeti](reports/cascade_summary.csv)
