# SHAP doğrulama ve model sağlamlığı notu

## Uygulama denetimi

- Frozen manifestteki `Emre_HistGradientBoosting_full` kimliği ve parametre JSON'u kullanıldı; model hiperparametreleri değiştirilmedi.
- Açıklanan çıktı `predict_proba` içindeki sınıf 1 sütunudur. `classes_ == [0, 1]` doğrulandı. Dolayısıyla açıklamalar Default=1 olasılık ölçeğindedir.
- SHAP background 60, explanation sample ise ayrı ve çakışmayan satırlardan seçildi. Her iki küme de yalnızca kayıtlı eğitim indekslerinden yüklendi.
- One-hot parçaları önce aynı orijinal değişken altında satır bazında SHAP katkısı olarak toplandı. Grup önem sırası bu toplu katkının ortalama mutlak değeriyle hesaplandı. Bu, kategorik düzey parçalarını değişken öneminde bir araya getirir; farklı kategoriler arasındaki işaret iptali olabileceğinden tek tek one-hot önemlerinin toplamıyla aynı değildir.
- Bu denetimde önceki Aşama 5 değişken grafiği/tablosundaki toplama yöntemi düzeltildi: önceki sürüm one-hot sütunların ayrı mean-absolute değerlerini topluyordu; bu sürüm her satırda aynı orijinal değişkenin SHAP değerlerini önce topluyor, sonra mutlak değer ortalamasını alıyor. Bu yüzden kategorik değişkenlerin önemleri ve ilk 10 sırası önceki dosyalardan farklı olabilir. Model tahmini veya parametresi değişmedi.
- Pozitif SHAP katkısı ilgili örnekte Default=1 olasılığını background taban değerine göre yükseltir; negatif katkı düşürür. Bu bir nedensellik ifadesi değildir.

## Örneklem sağlamlığı

Seed 42, 123 ve 2025; her biri için 240, 500 ve 1.000 açıklama satırı kullanıldı. Aynı 60 eğitim satırlık background tüm koşullarda sabit tutuldu. Tüm koşullarda aynı dondurulmuş model kullanıldı.

- Farklı koşullar arasındaki Spearman sıra korelasyonu: minimum 0.9912, medyan 0.9971, maksimum 1.0000.
- Aşağıdaki değişkenlerin kaç koşuda ilk 10'da yer aldığı:
- Age: top 10 içinde 9/9 koşu
- CreditScore: top 10 içinde 9/9 koşu
- EmploymentType: top 10 içinde 9/9 koşu
- HasCoSigner: top 10 içinde 9/9 koşu
- HasDependents: top 10 içinde 9/9 koşu
- Income: top 10 içinde 9/9 koşu
- InterestRate: top 10 içinde 9/9 koşu
- LoanAmount: top 10 içinde 9/9 koşu
- MonthsEmployed: top 10 içinde 9/9 koşu
- NumCreditLines: top 10 içinde 9/9 koşu
- `seed42_n1000` koşusunun ilk 10'u:
- Age: 0.10350
- InterestRate: 0.08220
- MonthsEmployed: 0.05956
- Income: 0.04704
- LoanAmount: 0.04580
- HasCoSigner: 0.02510
- EmploymentType: 0.02162
- HasDependents: 0.02076
- CreditScore: 0.01836
- NumCreditLines: 0.01630

Spearman değerleri tüm 16 orijinal değişkenin sıralamasını karşılaştırır. Örneklem arttıkça rankların daha kararlı olması beklenebilir, fakat farklı seed'ler ve sabit background da etkili olabilir; bulgular bu SHAP tasarımı ve eğitim dağılımıyla sınırlıdır.

## Eğitim verisinde değişken ilişkileri

Eğitim Default=1 oranı %11.61; sınıf dengesizliği göz ardı edilmemelidir.

Sayısal değişkenlerin dağılımları sınıfa göre `top_features_training_distribution.png` içinde karşılaştırılmıştır. Önceki EDA Pearson korelasyonlarıyla işaret karşılaştırması:
- Age: eğitim Pearson korelasyonu -0.1679; dağılımlar sınıfa göre karşılaştırıldı.
- InterestRate: eğitim Pearson korelasyonu +0.1310; dağılımlar sınıfa göre karşılaştırıldı.
- MonthsEmployed: eğitim Pearson korelasyonu -0.0982; dağılımlar sınıfa göre karşılaştırıldı.
- Income: eğitim Pearson korelasyonu -0.0998; dağılımlar sınıfa göre karşılaştırıldı.
- LoanAmount: eğitim Pearson korelasyonu +0.0871; dağılımlar sınıfa göre karşılaştırıldı.

Korelasyon doğrusal ve marjinal ilişkidir; SHAP ise eğitilmiş, doğrusal olmayan modelin koşullu tahmin katkılarını özetler. Örneğin Income için SHAP ortalama işaretinin Pearson korelasyonuyla farklı olması tek başına hata kanıtı değildir; nonlinear eşikler, etkileşimler ve diğer özelliklere koşullama bunu açıklayabilir. Bu nedenle yönleri evrensel veya nedensel etki olarak yorumlamayın.

Kategorik eğitim oranları:
- Education: kategoriler arası eğitim default oranı %10.61–%12.84
- EmploymentType: kategoriler arası eğitim default oranı %9.48–%13.62
- HasCoSigner: kategoriler arası eğitim default oranı %10.36–%12.87
- HasDependents: kategoriler arası eğitim default oranı %10.52–%12.71
- HasMortgage: kategoriler arası eğitim default oranı %10.88–%12.35
- LoanPurpose: kategoriler arası eğitim default oranı %10.26–%12.23
- MaritalStatus: kategoriler arası eğitim default oranı %10.39–%12.56

Önceki EDA tablosunda da oranlar aynı eğitim kapsamındaydı; bu analiz onları farklı biçimde görselleştirir. Bu oranlar kategoriler arası ham karşılaştırmalardır, diğer değişkenlere göre ayarlanmış etkiler değildir.

## Model ve veri sınırlamaları

- **Sınıf dengesizliği:** Eğitimde Default=1 oranı yaklaşık %11.61. PR-AUC bu nedenle ana metrik olarak anlamlıdır; eşik 0.5 ve sınıf ağırlıkları hata maliyetlerini bütünüyle çözmez.
- **FP/FN maliyetleri:** FP, yanlış ret veya gereksiz inceleme gibi borçluya dönük maliyetler taşıyabilir. FN, temerrüt riskinin kaçırılması nedeniyle kredi verene zarar verebilir. Kurum, mevzuat ve başvuru süreci olmadan parasal maliyetleri nicelleştirmek mümkün değildir.
- **Kaynak/toplama belirsizliği:** CSV ve Kaggle tanımı tek başına örnekleme çerçevesini, veri toplama tarihlerini, dahil edilme/dışlanma kurallarını ve hedef etiket doğrulamasını yeterince belgelemiyor. Bu nedenle temsil gücü hakkında güçlü iddia kurulamaz.
- **Zaman ve güncellik:** Mevcut özelliklerde açık bir başvuru/loan vintage zamanı yok. Zaman bazlı drift veya güncellik doğrulaması bu veriyle yapılamadı.
- **Yanlılık:** Demografik ve sosyoekonomik özellikler bulunuyor. Gruplar arası hata oranı/fairness analizi bu aşamanın kapsamına alınmadı; vekil değişkenler ve tarihsel eşitsizlik ihtimali vardır.
- **Genellenebilirlik:** Tek Kaggle CSV'sinin dağılımı gerçek bir kurumun başvuru akışını, başka dönemleri veya başka nüfusları temsil etmeyebilir. Harici doğrulama ve dağılım kayması değerlendirmesi yoktur.
- **SHAP:** SHAP model tahminlerini açıklama yöntemidir; nedensel etki, adalet sertifikası veya bireysel finansal karar gerekçesi değildir.

## Test verisi sınırı

Bu aşamadaki SHAP, sayısal/kategorik ilişki görselleri ve sağlamlık hesapları yalnızca eğitim indeksleriyle üretildi. Final test değerlendirmesi çalıştırılmadı ve yeni test tahmini üretilmedi.
