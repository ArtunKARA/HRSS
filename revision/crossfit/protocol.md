# Değerlendirme planı

0e34b8b tabanında 26 sabit kural. Birincil hard_filter. Seçim gerekçesi önceki pair_only alarmlarını koruması, voted eklemelerine öğrenilmiş doğrulama uygulaması ve iki modda doğrulamada ilave yanlış alarm vermemesi. Aynı koşulu sağlayan başka adaylar mevcut. no_reg ve plain gerilim tahmini etkisini, plain ile mined zor negatiflerin etkisini, raw_filter ile plain_filter ve hard_filter doğrulamayı, current ile sustained ve rail_safe güç eklemelerini ölçer. Yeni eşik seçimi yapılmayacak.

İki arşiv çekilişinde ayrı ayrı yüksek güçte değişen gerilim satırlarında sistem recall > %74,18. Her ayrımda etiketli ve temiz FPR ayrı ayrı < %1. Ana grup ve son kronolojik blokta iki modda güç recall > %80. Ayrıca tekil ayrımları bildir. Geçmiş çekilişler ve test grupları bilindiğinden sonuçlar keşifsel, dış doğrulama sayılmaz. Veri hazırlığı ve üçlü iç bölme çevrim bazlı.
