# EffiTrack | Uzun eğitim ve sensör bağımlılıkları

[Deney planı](protocol.md) · [Önceki pilot](../diffusion/README.md) · [Denetim](verify.py)

## Düzen

Orijinal anomali dosyaları ve önceki beşli çevrim ayrımı kullanıldı. Her mod için üç grup eğitim, bir grup doğrulama ve bir grup test olarak döndürüldü. Önceki veri üzerinde tekrarlanan araştırma nedeniyle yeni bir dış test gereklidir. Eğitim girdisi tam sayıya yuvarlanan 18 sensör kanalıdır. Zaman damgası, anomali alt türü ve normal karşılıklar yeni sınıflandırıcılara verilmedi. Orijinal etiket eğitimde kullanıldı. Kaydırılmış etiket yalnızca alarm değerlendirmesinde kullanıldı.

DGOT 256 ve 1.280, kantil dönüşümlü TabDDPM 2.048 ve 4.096 güncelleme ile eğitildi. TabQuantile önceki pilotun ek TabDDPM çeşididir. Üreticilerin her katında başlangıç tohumu bütçeler arasında eşlendi. Ayrı başlangıçlardan çalıştırıldı. GPU koşularında CUDA Graph ile DGOT eğitim adımı tekrarlandı. Eğitim sayısına sekiz gerçek ısınma adımı dahildir. [Önceki kaynak sürümleri](../diffusion/sources.py) korundu. CPU koşularında eski kısa bütçeli örnekler ve temel skorlar tekrar kullanıldı.

## Sensör kısıtı

Her sentetik satır için eğitimdeki **pozitif** satırlar arasından en yakın 32 komşu seçildi. Uzaklıklar eğitim kanallarının standart sapmasıyla ölçeklendi. BLO, BHL, BHR ve BRU için konum, güç ve gerilim üçlüsü birlikte en yakın komşu bloğuyla değiştirildi. HR ve HL altı kanallı tek blok olarak taşındı. Hiçbir eğitim dışı donör kullanılamaz. Bu işlem üretim sonrasıdır. Kısıtlı satırların tüm blokları pozitif eğitim kümesinde görülmüştür. Bu sonuç dönüşümün tanımı gereğidir. Farklı sürücüler farklı donörlerden gelebilir. Tüm makinenin fiziksel geçerliliği veya zaman içindeki davranışı doğrulanmadı. Pozitif satırdan alınan parçalar tek başına anomaliyi taşımayabilir.

Kalite tablosunda unseen_pair pozitif eğitim örneklerinde bulunmayan aynı sürücü güç-gerilim çiftlerinin oranıdır. Önceki pilotta referans tüm eğitimdi. copy_positive tam satır eşleşmesini, unique benzersiz satır oranını ve corr_mae pozitif eğitim ile sentetik verinin korelasyon matrisleri arasındaki ortalama mutlak farkı gösterir.

## Ölçüm

Her üretici, bütçe ve dönüşüm için 10 katın her birinde 100 ağaçlı RF, XGBoost ve LightGBM eğitildi. GPU üretimlerine karşılık 240 sınıflandırma koşusu vardır. 60 kontrol orijinal pilotun artırmasız ve SMOTE kollarıdır. Ağaç modelleri CPU üzerinde çalıştı. Eğitim sınıfları artırma kollarında eşitlendi. Eşikler her modelin doğrulama F1’i üzerinden seçildi. means.csv, her mod için 15 ölçümün aritmetik ortalamasıdır. bootstrap.csv, kat dışı kararları birleştirerek hesaplanan üç ayrı F1 değerinin ortalamasındaki farkı ölçer.

Eski guard0.8 kararları yalnızca on eşleşen group katında kullanıldı. Üç sınıflandırıcının ortalama skoru doğrulama negatiflerinin maksimumunu kesin olarak aşarsa ek alarm verildi. Bu yöntem eski alarmı kaldıramaz. Her çevrimin son satırı iki etiket düzeninden de çıkarıldı. shift=0 özgün etiket, shift=1 bir sonraki ölçümün etiketidir. Güç recall paydası güç olarak sınıflandırılan çevrimlerin pozitif satırlarıdır. Bu alt tür bilgisi yalnızca raporlama içindir. En yüksek FPR tek bir katı, ortalama F1 beş katı ve güç recall birleştirilmiş sayımları gösterir.

İki bootstrap tablosu 5.000 eşleştirilmiş çevrim örneklemesi ve yüzde 95 yüzdelik aralıkları kullanır. Sabit tahminlerin belirsizliğini ölçer. Çoklu karşılaştırma düzeltmesi ve farklı tohumlarla yeniden eğitim yapılmadı. Farklar ham oran cinsindendir. Yüzde puana çevirmek için 100 ile çarpılır.

## Yeniden üretim

HRSS kökünde mevcut dosyaları denetlemek için aşağıdaki komutları ayrı ayrı çalıştırın.

    .\.venv-review\Scripts\python.exe revision/physics/verify.py cuda
    .\.venv-review\Scripts\python.exe revision/physics/verify.py cpu

Temiz bir çalışma kopyasında, önceki revision/diffusion kaynakları ve skorları, checklist/benchmark, joint/budget, dual/te, specialists/provenance.csv ve orijinal veri dosyaları gereklidir. Bu deney klasöründeki cuda ve cpu çıktılarını yeni kopyaya taşımayın. [GPU betiği](run_gpu.ps1) mevcut sonuçları korumak için dolu dizinde durur. Windows, Python 3.12 ve önceki pilot ortamı kullanıldı. GPU için ayrı PyTorch 2.9.1+cu128 kurulumu gerekir.

    .\.venv-review\Scripts\python.exe -m pip install --no-deps --target "$env:LOCALAPPDATA/hrss-cu128" --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1+cu128
    .\revision\physics\run_gpu.ps1

CPU deneyi için her iki adla (DGOT, TabQuantile) train.py cpu AD 0 1 ardından evaluate.py cpu AD çalıştırılır. Sonra report.py cpu, verify.py cpu ve paired.py cpu çalıştırılır. Donanım ve kitaplık farkları eğitim çıktısını değiştirebilir. Arşivde örnekler, skorlar ve kayıplar saklanır. Ağırlıklar dahil değildir.
