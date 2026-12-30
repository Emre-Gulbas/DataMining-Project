# Hata analizi notu

Bu özet, daha önce kaydedilmiş `final_test_results.csv` içindeki toplu confusion matrix sayımlarından üretildi. Dosyada satır bazında test tahminleri, olasılıklar veya test satırı indeksleri bulunmadığından FP/FN örneklerini anonim indekslerle listelemek ve hataların özelliklerde yoğunlaşıp yoğunlaşmadığını incelemek mümkün değildir. Bu aşamada test için yeni tahmin üretilmedi.

Dondurulmuş HistGradientBoosting full modelinde eşik 0.5 iken FP=13657, FN=1931. FP, gerçekte temerrüde düşmeyen bir kişinin modelce temerrütlü sınıflanmasıdır; kredi reddi veya ek inceleme gibi gereksiz maliyetler doğurabilir. FN, temerrüde düşen kişinin güvenli sınıflanmasıdır; kredi kaybı ve riskin düşük tahminiyle sonuçlanabilir. Bu olası etkiler bağlama bağlıdır ve sayımlar tek başına bireysel sonuçları göstermez.

## SHAP yorum sınırı

SHAP değerleri bu modelin tahminini açıklamaya yardımcı olur; nedensellik veya gerçek dünyadaki kredi riskinin kanıtı değildir. Sonuçlar veri örneklemi, kodlama, bağımlı özellikler ve seçilen modelden etkilenir. Veri setinin temsil gücü, zaman içindeki değişim, ölçülmeyen değişkenler ve olası tarihsel/toplumsal yanlılıklar ayrıca değerlendirilmelidir. Finansal kararlarda bu model tek başına karar verici olarak kullanılmamalıdır.
