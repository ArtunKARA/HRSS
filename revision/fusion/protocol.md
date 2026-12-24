# Tam sayı girdili birleşim planı

Önceki lattice ve dual araştırmaları aynı çevrimleri kullandı. Sonuçlar keşifseldir. Önceki hataların bilgisiyle seçilen mimari dış test olarak yorumlanmaz. Bu dizindeki hiçbir aday katın testinden eşik öğrenmeyecek.

Eski sync/states ve sync/aligned içindeki konum ve gerilim LightGBM modellerini tam sayı normal eğitim çevrimleriyle sıfırdan eğit. Dört model, her ayrımda iki iç referans ve sentetik eğitim bölmesi. Önceki monitor, guarded ve stable kararlarını tam sayı akışında yeniden hesapla. Güç için lattice/integer_replay ve verified ile doğrulanan guard_cusum kullan. Önceki kapsamlı zincirin sonraki özel gerilim modellerinin skorları içeri alınmayacak.

Birincil fusion her modda güç kararını korur, ek konum ve gerilim alarmlarını önceki iki ham alarmın desteğiyle kabul eder. Hareket veya güç dalı reddedilmişse ek dal bunu geçersiz kılmaz. Önceden belirli karşılaştırmalar sadece güç, asenkron, durum, tam destek, tek ve üç geçmiş gözlem, önceki dual gibi standartta filtresiz ve optimized modda iki geçmiş gözlem, güçlü alarmın kısa sürdürülmesi. Eşikler sonuçlara göre değişmez.

Hedefler her iki eşlenik etiket düzeninde optimize son blok F1 > %85 ve güç > %80, group1 güç > %80, tüm 46 ayrımda FPR < %1. Tam destek, ayrı temiz kontrol, standart block3, çevrim alt grupları ve beş grubun toplamı ayrıca sunulur. Kaydırma çevrim sınırını geçmez. Bağımsız sentetik çekiliş için tohum 923179. Son blok temiz çevrimlerinde 32 satır boyunca konum ve gerilim için sabit ve ölçüm yenilemesiyle eşzamanlı bozulma, güç için çarpan uygulanır. Algılayıcılara maske verilmez.
