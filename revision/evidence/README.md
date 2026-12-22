# EffiTrack için etiket kökeni ve beş açık madde

Başlangıç 7340f85. Bu ek yalnız kanıt incelemesidir. Eğitim, tahminler, ham etiketler ve önceki sonuçlar değişmedi. Normal eşleştirmeleri ve türetilmiş bilgiler hiçbir sınıflandırıcıya verilmemelidir.

## 1.2 Etiketler ve anomali üretimi

**Doğrulanan kaynak.** [inIT veri kartı](https://www.kaggle.com/datasets/init-owl/high-storage-system-data-for-energy-optimization) dört dosya ve hazır ikili etiketleri tanımlar. [Kaggle sürüm bilgisi](https://www.kaggle.com/api/v1/datasets/view/init-owl/high-storage-system-data-for-energy-optimization) 19 Temmuz 2018 tarihli ikinci sürümü listeler. [Kaynak denetimi](origin/source.csv) satır sonları LF yapıldığında projedeki dört dosyanın tamamının indirilen arşivle aynı olduğunu gösteriyor. İndeks 0 sürüm 2, indeks 1 sürüm 1 isteğidir. İki istek de aynı içeriği döndürdü. Sürüm açıklamasındaki son satır silinmesini bağımsız doğrulayamadık. İki farklı sürümde tekrarlanmış deney iddiasında bulunmuyoruz.

**Yayın kanıtı.** [von Birgelen ve Niggemann, ETFA 2017, bölüm IV.B](https://zenodo.org/records/1409666/files/SOM_HybridAutomata_PdfExpressSigned.pdf#page=6) ve [IMPROVE kitap bölümü, 4.2](https://phlconnect.ched.gov.ph/admin/uploads/add217938e07bb1fd8796e0315b88c10/2018BookIMPROVE-InnovativeModellingApp.pdf#page=55) bu düzenekte normal çevrimlere yapay müdahaleler uygulandığını bildiriyor. Sinyal genliği değiştiriliyor, zaman dizisi kısaltılıyor veya sabit bölümler ekleniyor. İlk yayındaki 107 eğitim ve 113 değerlendirme çevrimi bu dosyalarla eşleşmiyor. [Hranisavljevic ve arkadaşları, s. 14](https://arxiv.org/pdf/2010.15415#page=14) da farklı bir deneyde yapay müdahaleler raporluyor. Bu kaynaklar yöntem ailesini destekliyor. Yayımlanan dört dosyaya ait özgün üretim betiği ve onay süreci belgelenmiyor.

**%60 iddiası.** [Bayraktar ve Gökçen, s. 94](https://dergipark.org.tr/tr/download/article-file/1273723) etiketleme için %60 bildiriyor. Atıf verilen ETFA çalışmasında eşik algılayıcıya ait. Yerel DatasetAndPreprocessing/src/main/scala/AnomalyDetection.scala normal dosyaları okuyor. Sigma 1 için uygulanan dalgacığın en büyük mutlak değeri 1/(√3 π^0,25) ≈ 0,434. Bu fonksiyon 0,6’yı aşamaz. Hazır Labels sütununu bu kodun ürettiğini veya %60’ın özgün etiket eşiği olduğunu yazmayın.

### Dosyalar ne gösteriyor?

Zaman damgası geriye döndüğünde çevrimi sıfırladık. Normal ve anomalili dosyaları mod ve çevrim sırasıyla eşledik. 18 ölçümü ondalık değerleri yuvarlamadan karşılaştırdık. İlk satır etiketi sıfır. Sonraki satır etiketi önceki satırda herhangi bir ölçüm farklıysa veya karşılık gelen normal satır yoksa bir, aksi halde sıfır. Zaman damgası farkı bu kurala girmez.

| Ölçüm | Standart | Optimize |
|---|---:|---:|
| Satır | 23.645 | 19.634 |
| Pozitif | 5.670 (%23,98) | 4.517 (%23,01) |
| Çevrim | 106 | 111 |
| Pozitif aralık | 106 | 115 |
| Aynı satırı kullanan kuralın uyuşmazlığı | 162 | 180 |
| Önceki satırı kullanan kuralın uyuşmazlığı | 0 | 0 |
| Normal eşini bir çevrim kaydırınca uyuşmazlık | 17.869 | 15.006 |

Bu oranlar seçilmiş dosyalardaki etiket yoğunluğudur. Örneğin standart çevrim 0'da BLO gücü 92–154 indislerinde 9395,661157 birim artarken 93–155 indisleri pozitif. Her modda 50 çevrimin son satırında fark var, sonraki çevrime taşımadık. Son noktaları otomatik düzeltmedik. Sıfır hata bir **dosya ilişkisi** gösterir. Özgün kod, kasıt veya çevrimdışı karşılaştırmanın canlı başarısı anlamına gelmez.

[Çevrim denetimi](origin/cycles.csv) için aynı konumdaki özdeş 18'li vektör sayısını o moddaki bütün normal çevrimlerle kıyasladık. 217 eşleşmenin 212'si açık ara şartı aranmadan tek başına en yüksek sayıyı verdi. [Beş istisna](checks/pairing.csv) içinde standart 53 ve optimize 48, 53, 55 yalnız kendi normal çevriminden bir bitişik blok silinerek tam üretilebildi. Standart 21'de 53 satır aynı sensör vektörünü taşıyor. Zaman damgaları yalnız 21. normal çevrimin başlangıcıyla birebir uyuşuyor. Bu son eşleşme sensörler üzerinden doğrulanmadı. İndisler sıfırdan başlıyor.

### Tür, şiddet ve süre

| Eşleşen çevrimin özelliği | Standart pozitif aralık | Optimize pozitif aralık |
|---|---:|---:|
| Daha kısa | 33 | 31 |
| Daha uzun | 15 | 15 |
| Yalnız güç farkı | 17 | 16 |
| Yalnız konum farkı | 12 | 13 |
| Yalnız gerilim farkı | 6 | 4 |
| Birden fazla kanal | 23 | 36 |

[Aralık kayıtları](origin/intervals.csv) başlangıç, bitiş, satır sayısı ve son eksi ilk zaman damgasını içerir. [Tür özeti](origin/types.csv) çevrim sınıfını o çevrimdeki aralıklara atar. Bunlar 221 bağımsız fiziksel arıza değildir. Uzunluk değiştiğinde indekslerin kayması başka sensör farkları da yaratabilir. Daha önceki [dizi incelemesinde](../specialists/provenance.csv) 65 kısa çevrimden 31'i tek parça silme, 30 uzun çevrimden 28'i tek sabit blok ekleme ile birebir açıklanabildi.

[Kanal incelemesi](origin/signals.csv) eşit zaman ve uzunluğa sahip çiftlerde değişen değerleri ölçer. 201 çevrim–kanal çiftinin 143'ünde sabit çarpanla uyum var. Yaklaşık ×1,20 için 75, ×1,30 için 46, ×0,70 için 18, ×0,996 için 4 çift. Ayrıca 9 sabit fark, 25 ayırt edilemeyen ve 24 diğer örüntü var. En az iki farklı referans düzeyi, oran veya fark yayılımı < 10⁻⁷ şartı uygulandı. Aynı çevrim birden çok kanalla sayılabilir. Bu büyüklükler gözlenen sayısal değişimi ifade eder. Klinik veya endüstriyel tehlike derecesi atamadık.

**Kalan P0 belgesi** dosya sürümüne özgü üretici kaydı, etiket kaymasının nedeni, olay kimlikleri ve doğrulayan ekip. Sağlayıcıya gönderilmek üzere [soru taslağı](provider.md) hazırlandı. Kimseye mesaj gönderilmedi.

## 4.1 ve 4.2 Fiziksel tutarlılık

[Yeni test](checks/augmentation.csv) yalnız eğitim katındaki değerleri referans aldı. Beş kat toplamında standart SMOTE satırlarının 16.682/36.915, optimize satırların 14.483/31.800 kadarında en az bir sürücünün eğitimde görülmemiş güç–gerilim çifti var. Aynı sayıda gerçek pozitif blok tekrarında sayı sıfır. Bu test tam eşitlik aradığı için sürekli değerlerin ara noktalarına duyarlı. Görülmemiş değer fiziksel imkânsızlık kanıtı değildir. [Önceki zamansal denetimde](../phase/README.md) türetilmiş özelliklerde tanım ihlali ayrıca gösterildi. Ana kıyasta sentetik interpolasyonu zorunlu tutmayın.

[HRSS sinyal açıklaması](https://ceur-ws.org/Vol-2845/Paper_2.pdf#page=2) konum, güç ve gerilimi tanımlar. Akım kanalı, kalibrasyon ve faz toleransları doğrulanmadığından Weg üzerinden akım türetmedik. Ham SMOTE için fiziksel uygunluk sertifikası verilemez.

## 6.1 Eşik seçimi

KafkaConsumerRF.scala içindeki varsayılanlar 0,20 ve 0,80. Eşitlikte 0,20 normal, 0,80 manuel inceleme. İlk kayıt 5e34bed. Bu iki sayının başlangıçta nasıl optimize edildiği bulunamadı. ModelandPerformanceAnalysis/scripts/run/run_bv_full_suite.py içindeki build_threshold_sweep için [36 aday](checks/thresholds.csv) yeniden değerlendirildi. Üst eşik 0,80 sabit. Etkili recall kaybı en çok 10, otomatik alarm FPR artışı ve precision kaybı en çok birer yüzde puan. Beş uygun seçenekten en düşük inceleme yükünü 0,40 verdi. Yük %86,48’den %65,22’ye düşerken etkili recall %98,91’den %90,28’e indi. Bu eski taramanın yeniden hesaplanmasıdır. Bağımsız test veya yeni dağıtım kararı değildir.

## 8.1 Ekipman tanımları

Veri kartına göre BHL ve BHR dikey hareket ettirilebilen orta bantlar, BLO ve BRU sabit bantlar, HL ve HR raylar. [Şekil ve konum notları](../checklist/paper_notes.md) yerleşimi açıklar. Resmî Almanca açılım doğrulanamadığı için makalede işlevsel etiketleri kullanın.

## Tekrar üretim

Proje kökünde, önceki .venv-review ortamında yeni çıktı adlarıyla çalıştırın. Kaggle API yolu https://www.kaggle.com/api/v1/datasets/download/init-owl/high-storage-system-data-for-energy-optimization için datasetVersionNumber=2 ve 1 isteklerinden gelen arşivleri sırayla verin. Mevcut klasörlere yazılmaz.

```text
python revision/evidence/audit_origin.py verify_origin v2.zip v1_request.zip
python revision/evidence/controls.py verify_checks
```
