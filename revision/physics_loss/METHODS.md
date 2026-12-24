# EffiTrack | Türevlenebilir Fizik Kayıplı Difüzyon — Yöntem ve Tekrar Üretim Belgesi

[Dondurulmuş Protokol](protocol.md) · [Özet Rapor](README.md) · [Makale ve Hakem 3 Yanıtı](manuscript.md) · [Önceki Tur](../physics/README.md) · [İlk Pilot](../diffusion/README.md)

## 1. Veri Düzeni ve Sızıntı Engelleri

- **Koruma kuralı:** Bu çalışma tamamen `revision/physics_loss/` altında izole yürütüldü. `Data/`, `revision/diffusion/`, `revision/physics/`, `revision/dual/`, `revision/joint/`, `revision/checklist/` ve `revision/specialists/` altındaki hiçbir mevcut dosya değiştirilmedi.
- **Veri ve girdiler:** Orijinal `Data/HRSS_anomalous_standard.csv` (106 çevrim) ve `Data/HRSS_anomalous_optimized.csv` (111 çevrim) dosyaları SHA-256 doğrulaması ile okundu (`common.py:read_mode`). Tüm 18 sensör kanalı (6 sürücü × `[Weg/Konum, Power/Güç, Voltage/Gerilim]`: `BLO, BHL, BHR, BRU, HR, HL`) ölçekleme, üretim ve sınıflandırma öncesinde tam sayıya yuvarlandı (`np.rint`); ondalık sızıntısı sıfırdır. Zaman damgası, alt-tür etiketi (`provenance.csv`), gelecek satırlar ve normal dosya satırları hiçbir üreticiye, fizik kaybına veya yeni sınıflandırıcıya verilmedi.
- **Eşleşen 10 grup katı:** Her modda `GroupKFold(5, shuffle=True, random_state=42)` ile 3 grup eğitim (`tr`), 1 grup doğrulama (`va`), 1 grup test (`te`) döndürüldü. Her katın indeksleri `revision/checklist/benchmark/{mode}_{fold}.npz` ve `revision/joint/budget/{mode}_group{fold}.npz` ile birebir eşitlik açısından doğrulandı ve `tr/va/te` çevrim kümelerinin tamamen ayrık olduğu doğrulandı.

## 2. Çok Tohumlu Üreticiler ve Türevlenebilir Fizik Kaybı

- **Tohum planı:** 3 bağımsız tohum (`seed_id ∈ {0, 1, 2}`): `seed = 1200 + fold + 100 * mode_idx + 1000 * seed_id`. `seed_id = 0` önceki turun (`revision/physics/train.py`) tohumlarıyla birebir eşleşir; `seed_id = 1, 2` iki bağımsız tekrardır. Toplam 120 GPU üretimi (`2 aile × 2 varyant × 3 tohum × 10 kat`).
- **Türevlenebilir `PhysicsSensorLoss` (`physics_loss.py`):** Tüm istatistikler, Ridge güç-gerilim tahmincileri, ray bağlantısı katsayıları ve benzersiz pozitif `(power, voltage)` çift tabloları **yalnızca ilgili katın eğitim bölümü `(x_train, y_train)`** üzerinde kuruldu:
  1. `corr` ($w_{\text{corr}}=1,0$): 18×18 Pearson korelasyon matrisi Smooth-L1 uyumu + hafif moment düzenlileştirmesi (`0,15 × (mean² + (std − 1)²)`).
  2. `pv` ($w_{\text{pv}}=0,5$): 6 sürücünün her biri için donmuş 2. derece polinom Ridge tahmincileri (`power ~ (voltage, position)` ve `voltage ~ (power, position)`), eğitim $R^2$ ağırlıklı.
  3. `rail` ($w_{\text{rail}}=0,5$): 6×6 `HR-HL` korelasyon uyumu + çift yönlü `HR ↔ HL` Ridge uyumu + ray konum farkı (`|Weg_HR − Weg_HL|`) 95. yüzdelik sınırı.
  4. `pair` ($w_{\text{pair}}=1,0$, $\tau=0,025$): Sürücü başına eğitim pozitifindeki benzersiz `(power, voltage)` çiftlerine Gibbs-gradyanlı yumuşak en yakın uzaklık.
  5. `bound` ($w_{\text{bound}}=0,25$): Eğitim `[lo, hi]` aralığı dışına taşma cezası.
- **DGOT (`train_dgot.py`):** 1.280 güncelleme, yığın boyutu 64, RTX 5070 Laptop GPU (`torch 2.9.1+cu128`, CUDA Graph). `dgot_base` (`phys_weight=0,0`) ve `dgot_phys` (`phys_weight=0,5`, `phys_mode="both"` = 0,5 tek adımlı `x0_hat` + 0,5 dört adımlı geri üretim, `grad_clip=10,0`; ağırlık yalnızca fold-0 eğitim+doğrulama üzerinde kalibre edildi). 60 koşu toplam 765,5 sn sürdü.
- **Kantil TabDDPM (`train_tabddpm.py`):** 4.096 güncelleme, yığın boyutu 64, 64 difüzyon adımı, eğitimden öğrenilen `QuantileTransformer(n_quantiles=1000, output_distribution='normal', random_state=42)`. `DifferentiableQuantileInverse` (`grad_floor=1e-2`, ileri geçiş farkı `7,8e-5`) ile `x0_hat` kantil uzayından fiziksel sensör uzayına türevlenebilir biçimde taşındı. `tabddpm_base` (`phys_weight=0,0`, izole-RNG tanısal kayıt her 16 adımda) ve `tabddpm_phys` (`phys_weight=0,04`, `qbound_weight=0,50`, `B=128` pozitif yığın, `t ∈ [0, 24)`, `alpha_bar_t` ağırlıklı, `warmup=512`, her 4 adımda, `grad_clip=1,0`; ağırlık yalnızca fold-0 eğitim fizik metrikleri üzerinden kalibre edildi). 60 koşu toplam 984,1 sn sürdü.
- **Aşağı akış sınıflandırıcılar (`eval_dgot.py`, `eval_tabddpm.py`):** Her `(varyant, tohum, mod, kat)` için CPU üzerinde 100 ağaçlı `RF`, `XGB` ve `LGB` (`random_state=42`), sınıfları eşitlenmiş tam sayılı `[x_train; samples]` ile eğitildi (`n_gen = len(y_tr) − 2 * sum(y_tr)`). Tekil eşikler doğrulama F1’i (`cutoff(y_val, scores_val)`) ile seçildi.

## 3. Yalnızca Doğrulama Verisiyle Model ve Eşik Seçimi (`select_and_integrate.py`)

Önceki turda test sonuçlarına bakılarak yapılan seçim ve yalnızca `shift=0` negatif maksimumunun (`max(v[y_va==0])`) kullanılması Optimize modda `%1,56–%1,63` FPR’ye yol açmıştı. Bu turda test verisinden yapısal olarak ayrılmış bir doğrulama-seçim mimarisi kuruldu:

1. **Doğrulama `guard0.8` yeniden kurulumu:** Her katın `va` bölümü için `guard0.8` kararları, yalnızca eğitim çevrimlerinin normal verisi (`np.isin(ng, g[tr])`) ve arşivlenmiş `dual/flags` + `joint/budget` `va` dilimleriyle `revision/dual/policy.py` üzerinden yeniden hesaplandı (`te` dilimi için `revision/dual/te/{mode}_group{fold}.npz` ile bit-düzeyinde eşitlik doğrulandı).
2. **Nedensel onay kuralları:** Aday topluluklar (`dgot_base__ens`, `dgot_phys__ens`, `tabddpm_base__ens`, `tabddpm_phys__ens`, `phys_cross__ens` ve tekil tohum karşılıkları) için `agg ∈ {mean, min}`, çevrim içi nedensel ardışık onay `k ∈ {1, 2, 3}` (`s_k[t] = min_{j=0..k-1} score[t−j]`, ileri bakış yok) ve güvenlik payı `margin ∈ {0,00, 0,02, 0,05, 0,08, 0,12}` tarandı. Negatif kalibrasyon kümesi, eşlenik doğrulama satırlarında **her iki etiket kaydırmasında da negatif olan veya sınırda kalan satırları** (`(y[t]==0) | (y[t+1]==0)`) kapsadı.
3. **Çevrim-Dışı Bırakma (LOCO) doğrulaması:** Her `va_i` katında çevrimler tek tek dışarıda bırakılarak (`c ∈ unique(g[va_i])`), eşik `tau_{-c} = max(s_k[neg ∧ g ≠ c]) + margin` kalan doğrulama çevrimlerinden hesaplandı ve dışarıdaki `c` çevrimi üzerinde puanlandı. O(N) en büyük iki çevrim maksimumu algoritmasının kaba-kuvvet LOCO döngüsüyle birebir özdeşliği birim testle (`--self-test`) doğrulandı.
4. **Önceden dondurulmuş güvenlik kısıtları (test görmeden):**
   - Doğrulama LOCO en yüksek kat FPR `≤ %0,90` (hem `shift=0` hem `shift=1`),
   - Doğrulama LOCO en yüksek ek FPR `≤ %0,15` (`guard0.8` üzerine),
   - Doğrulama ortalama F1 her iki etiket kaydırmasında da `guard0.8` temelinin altında kalmamalı ve net artış göstermeli (aksi hâlde `guard0.8_only` seçilir).
5. **Üç seçim kapsamının açık ayrımı:**
   - **`fold_local` (en sıkı, sıfır çevrim örtüşmesi):** Kat `i`, politikasını yalnızca `va_i` LOCO sonuçlarından seçer; `te_i` çevrimleri hiçbir aşamada kullanılmaz.
   - **`per_mode`:** Mod başına 5 doğrulama katının LOCO sonuçlarından tek bir politika seçilir.
   - **`unified`:** 10 doğrulama katının tamamından her iki mod için tek bir birleşik politika seçilir.
   - *Önemli metodolojik not:* 5-katlı dönüşümlü `GroupKFold` yapısında (`va_i = folds[(i+1)%5]`), `per_mode` ve `unified` hiçbir test tahmini veya test etiketine erişmese de 5 doğrulama katının birleşimi çevrim kimlikleri açısından 5 test katıyla (farklı kat modellerinin çıktıları üzerinden) örtüşür. Bu nedenle `fold_local`, `per_mode`, `unified` ve tüm bireysel modeller/tohumlar tam şeffaflıkla birlikte raporlanmıştır.
6. **Bootstrap ve güç recall:** Tüm tekil ve kaskad %95 güven aralıkları, `revision/physics/paired.py` ile aynı biçimde `np.random.default_rng(75942)` ve 5.000 eşleştirilmiş çevrim yeniden örneklemesi ile hesaplandı. Güç recall paydası `revision/specialists/provenance.csv` üzerinden yalnızca raporlama amacıyla alındı.

## 4. Donanım, Ortam ve Yeniden Üretim

- **Ortam:** Windows, Python 3.12 (`.venv-review\Scripts\python.exe`), CUDA GPU için `$env:LOCALAPPDATA\hrss-cu128` üzerinde `torch==2.9.1+cu128` (NVIDIA GeForce RTX 5070 Laptop GPU).
- **Sıfırdan yeniden üretim (HRSS depo kökünden):**

```powershell
# 1. Paylaşılan modül ve fizik kaybı birim testleri
$env:PYTHONPATH = "$env:LOCALAPPDATA\hrss-cu128"
.\.venv-review\Scripts\python.exe revision/physics_loss/test_shared.py

# 2. Çok tohumlu DGOT (60 GPU eğitimi + 180 CPU sınıflandırıcı)
.\.venv-review\Scripts\python.exe revision/physics_loss/train_dgot.py
.\.venv-review\Scripts\python.exe revision/physics_loss/eval_dgot.py

# 3. Çok tohumlu Kantil TabDDPM (60 GPU eğitimi + 180 CPU sınıflandırıcı)
.\.venv-review\Scripts\python.exe revision/physics_loss/train_tabddpm.py
.\.venv-review\Scripts\python.exe revision/physics_loss/eval_tabddpm.py

# 4. Doğrulama-temelli seçim, çok tohumlu agregasyon, bootstrap ve Hakem 3 tabloları
.\.venv-review\Scripts\python.exe revision/physics_loss/select_and_integrate.py --self-test
.\.venv-review\Scripts\python.exe revision/physics_loss/report.py

# 5. Bağımsız denetim (sıfır sızıntı + tüm metriklerin ham dizilerden yeniden hesabı)
.\.venv-review\Scripts\python.exe revision/physics_loss/verify.py
```

Tüm üretilmiş raporlar `revision/physics_loss/reports/` altında, CSV/Markdown/LaTeX tabloları ise `revision/physics_loss/tables/` altında saklanır.
