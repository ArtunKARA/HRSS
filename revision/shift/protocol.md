# Bağımsız doğrulama için önerilen protokol

Bu protokol eldeki sonuçlar görüldükten sonra yazıldı. Mevcut karşılaştırmalar keşifseldir. Buradaki kurallar henüz toplanmamış bir seri içindir.

1. Eğitim kaynaklarını, kod sürümünü, sensör sırasını ve tahmin eşiğini bağımsız seriyi açmadan sabitle. Aynı fiziksel kayıttan türetilen normal ve arızalı varyantları aynı gruba koy. Aynı senaryonun kopyalarını farklı katlara dağıtma. Tarih, makine, üretim emri ve bağımsız olay kimliklerini veri sahibinden al.
2. İki modu ayrı değerlendir. Her birinde doğrulanmış normal çevrimleri, tek kanal sapmalarını, eşzamanlı çoklu sapmaları, duraklama ve zamanlama hatalarını kapsa. Doğal yaygınlıkla örneklenen saha serisini zenginleştirilmiş arıza testinden ayır. Dosya sırasını takvim zamanı olarak kabul etme.
3. İlk aday olarak güç ve gerilim özellikli LightGBM ile önceki sabit profilli CatBoost'u aynı satırlarda karşılaştır. İlk aday seçimi bu turdaki keşifsel sonuçlardan etkilendi. Yeni seri gelmeden eğitim ve doğrulama gruplarını kaydet. Referanslar yalnız eğitim gruplarından, eşik doğrulama F1'inden gelir. Yeni seri ile kalibrasyon yapılacaksa ayrı bir gruba ayır ve bunu ayrı deney olarak adlandır.
4. Mevcut satır ve geçmişi kullan. Çevrim başlangıcı sinyalini gerçek sistemde doğrula. Sabit saat sapması, fiziksel hız değişimi ve örnekleme sıklığı değişimini ayrı kaydet. Başlangıç bilgisi belirsizse ayrı sonuç bildir.
5. Birincil ölçütler mod başına satır F1 ve ortalama kesinlik (AP). Yanlış pozitif oranı, normal çevrim başına alarm, olay yakalama, başlangıçtan ilk alarma kadar süre ve kaçırılan olayları ayrıca göster. Bir isabeti tüm aralığa yayma. Operasyonel yanlış alarm bütçesi veri sahibince testten önce belirlenmeli.
6. Tahminleri iki model için aynı olay gruplarında sakla. Grup bazlı eşleştirilmiş bootstrap ile farkları raporla. Aynı gün veya makine içinde bağımlılık varsa daha üst düzeyde yeniden örnekle. Test sonrası model değişikliklerini yeni sürüm ve yeni bağımsız seri ile değerlendir.

Mevcut dosyalarda gerçek arıza türü, şiddet ve bağımsız teyit eksik. Karşılık dosyasıyla bulunan farklar bu bilgilerin yerine kullanılamaz.
