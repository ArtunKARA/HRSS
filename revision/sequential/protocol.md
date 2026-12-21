# Sabit değerlendirme planı

Başlangıç 53c8497. Beş arşiv kuralı dahil 25 seçenek. Birincil aday check. Geliştirmede iki modda da strictest ile aynı sayıda yanlış alarm üreten, temiz doğrulamada ek alarm vermeyen yeni seçenekler arasında en çok gerilim satırı yakalaması ve önceki hard_filter eklemelerini ardışık kanıtla denetlemesi nedeniyle seçildi. Eşikler kayıtlı test sonuçlarına göre değiştirilmeyecek.

Her iki arşiv çekilişinde güç en az 1000 iken gerçekten değişen gerilim satırlarında sistem recall > %74,18, 46 ayrımın her birinde etiketli normal ve eşlenmiş temiz kontrol FPR < %1, iki modun ana grup ve son blok güç recall > %80. Tekil güç sonuçları ayrıca denetlenecek. Önceden incelenmiş çevrimler ve çekilişler kullanıldığı için sonuçlar keşifsel.

Tahmin aralığının kapsaması temiz kontrol çevrimlerinde ölçülecek. Sabit eşikli cusum ve sprt, kalibre global ve phase, tek gözlem ve birikimli skorlar karşılaştırılacak. HR ve HL kazanç değişimi kolları ayrıca raporlanacak.
