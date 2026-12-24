# Yerel Kafka–Spark ve Tek Süreçli Python Yük Testi Özeti (Madde 7.1–7.5)

**Kaynak:** `revision/checklist/README.md` ve `revision/checklist/probe4/summary.csv` (ham veriler ve deney çıktıları değiştirilmeden aktarılmıştır).

## 1. Donanım ve Yazılım Konfigürasyonu

- **Yeni yerel test makinesi:** Intel Core Ultra 7 255HX, 20 fiziksel / 20 mantıksal çekirdek, 33.752.997.888 bayt (~31,4 GiB) RAM, Windows 11 x64, yerel geri döngü ağı (`127.0.0.1`, dış ağa kapalı).
- **Yeni yerel test yığını:** Python 3.12.14, Java 17.0.12, Apache Kafka 3.9.1 (tek yerel KRaft broker + denetleyici, konu başına 1 bölüm, broker üst sınırı 768 MiB), Apache Spark Core 3.5.5 (`local[2]`, tek JVM içinde 2 görev yuvası, 2 RDD bölümü, sürücü üst sınırı 2 GiB).
- **Arşiv proje referansı (ayrı raporlama):** Scala 2.11.8, Spark Streaming 2.3.1, Kafka istemci 2.0.0, varsayılan `local[*]` ve 10 sn mikro-parti. Eski broker sürümü ve özgün çalıştırma donanımı geriye dönük doğrulanmamıştır; yeni ölçümler eski çalıştırmaya atfedilmemelidir.
- **GPU eğitim ortamı (difüzyon ve fizik kaybı deneyleri için ayrı):** NVIDIA GeForce RTX 5070 Laptop GPU, `torch==2.9.1+cu128` (`revision/physics_loss/METHODS.md`).

## 2. Deney Tasarımı ve Skor Eşitliği

- Standard kat 0 eğitim verisinde eğitilen aynı 100 ağaçlı Random Forest modeli kullanıldı; test kayıtlarının 18 sensör özelliği döngüsel olarak beslendi (etiketler puanlamaya girmedi).
- 2 saniyelik ısınma (200 kayıt) sonrasında 100, 500 ve 2.000 kayıt/sn hedef hızlarda 5’er saniyelik trafik uygulandı (her yolda toplam 13.000 ölçüm + 200 ısınma kaydı).
- Tek süreçli Python ile JVM Kafka üretici/tüketici + Spark Core hattı arasında tüm 13.000 kayıtta birebir sıra ve olasılık skoru eşitliği doğrulandı.

## 3. Yük Testi Sonuçları (`summary.csv`)

| Hedef Hız (kayıt/sn) | Python Gerçekleşen (kayıt/sn) | Kafka–Spark Gerçekleşen (kayıt/sn) | Python p95 Gecikme (ms) | Kafka–Spark p95 Gecikme (ms) | En Yüksek Poll Sonrası Lag |
|---:|---:|---:|---:|---:|---:|
| 100 | 98,50 | 87,60 | 101,41 | 252,02 | 15 |
| 500 | 497,44 | 440,83 | 103,70 | 237,32 | 65 |
| 2.000 | 1.972,60 | 1.747,23 | 110,00 | 239,80 | 257 |

**Ölçüm kapsamı ve sınırlar:** `summary.csv` dosyası ayrıca süreç CPU saniyesi ve Spark JVM heap bellek örneklerini içerir (broker süreci hariçtir). Bu kısa tek-düğüm testlerinde tek süreçli Python daha düşük gecikme ve daha yüksek hız göstermiştir; sonuçlar çok düğümlü dağıtık ölçeklenme veya uzun dönemli üretim kapasitesi kanıtı olarak sunulmamalıdır.
