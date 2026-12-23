# İlgili çalışmalar

_Sahibi: Hep birlikte (taslak: Rol C)_

Bu bölüm kapsamlı bir tarama değil, projedeki tasarım kararlarının dayandığı çalışmaların kısa bir özetidir.

## Görüntüden beslenme takibi

**Im2Calories** (Meyers ve ark., ICCV 2015) tek fotoğraftan yemeği tanıyıp besin değerini tahmin eden mobil bir günlük
tasarladı; bilinen menüsü olan restoranların dışında porsiyon büyüklüğünü de tahmin etmek gerektiği için bölütleme ve
derinlik/hacim tahmini kullandı. **ECUSTFD** (Liang ve Li, 2017) kalibrasyon nesnesi (madeni para) ile hacim ve kütle
tahmini yapar. **Nutrition5k** (Thames ve ark., CVPR 2021) yaklaşık 5.000 gerçek tabağı bileşen ağırlıklarıyla ölçtü.
**Food Portion Benchmark** (Sanatbyek ve ark., IEEE Access 2025) 138 yemek sınıfında tartılmış porsiyonlar sunar. Bu
projede Nutrition5k ve FPB genel porsiyon öncülü için, FPB ayrıca geometri değerlendirmesi ve simülasyon için kullanıldı.

Bu çalışmalar porsiyonu görüntüden tahmin etmeye odaklanır. Bizim yaklaşımımız görüntü ipucunun yetmediği yerde
**kullanıcının kendi düzeltmelerini** ana bilgi kaynağı yapmaktır.

## Yemek tanıma ve Türk yemekleri

Türk yemekleri için görüntü sınıflandırma daha önce de çalışıldı (ör. Kayıkçı, Başol ve Dörter, *Classification of
Turkish Cuisine with Deep Learning on Mobile Platform*, UBMK 2019; TurkishFoods-25 veri setinin kartı bu çalışmaya atıf
ister). Omurga olarak **SigLIP 2** ailesinden (Tschannen ve ark., 2025) SigLIP2-base görüntü kodlayıcısı kullanıldı ve
son katmanları fine-tune edildi.

## Geometri ve derinlik

Tabak referanslı ölçüm, ölçek belirsizliğini bilinen bir nesneyle çözme fikrine dayanır. Yemek bölütlemesinde
**GrabCut** (Rother, Kolmogorov ve Blake, SIGGRAPH 2004), isteğe bağlı derinlikte **Depth Anything V2** (Yang ve ark.,
NeurIPS 2024) kullanıldı.

## Kişiselleştirme ve soru sorma

Kişisel porsiyon modeli standart **Bayesçi doğrusal regresyondur** (ör. Bishop, *Pattern Recognition and Machine
Learning*, 2006, bölüm 3); genel öncül ve kullanıcıya özel sapmalar hiyerarşik bir yapı kurar. Kullanıcının gösterilen
değere yaklaşma eğilimi, Tversky ve Kahneman'ın (Science, 1974) tanımladığı **çapalama** etkisidir; etiket güvenilirliği
için alınan önlemler buradan gelir ([rapor 06](06-m3-kisisel-model.md)).

Ne zaman soru sorulacağı bağlamsal bir bandit problemi olarak kuruldu (Li ve ark., WWW 2010). Algoritma olarak doğrusal
ödül varsayımlı **Thompson sampling** (Agrawal ve Goyal, ICML 2013) seçildi ([rapor 07](07-m4-bandit.md)).

## Küçük dil modelleriyle araç çağırma

Serbest metni araç çağrısına çevirmek için cihazda çalışabilecek küçüklükte **FunctionGemma 270M** hedeflendi
([model kartı](https://huggingface.co/google/functiongemma-270m-it)). Bu modelin hata yapacağı varsayıldığı için akış ona
bağımlı kurulmadı ([rapor 08](08-m5-ajan.md)).

## Kaynaklar

- Agrawal, S. ve Goyal, N. (2013). Thompson Sampling for Contextual Bandits with Linear Payoffs. ICML. <https://proceedings.mlr.press/v28/agrawal13.html>
- Bishop, C. M. (2006). Pattern Recognition and Machine Learning. Springer.
- Kayıkçı, Ş., Başol, Y. ve Dörter, E. (2019). Classification of Turkish Cuisine with Deep Learning on Mobile Platform. UBMK.
- Li, L., Chu, W., Langford, J. ve Schapire, R. E. (2010). A Contextual-Bandit Approach to Personalized News Article Recommendation. WWW.
- Liang, Y. ve Li, J. (2017). Computer vision-based food calorie estimation: dataset, method, and experiment. <https://arxiv.org/abs/1705.07632>
- Meyers, A. ve ark. (2015). Im2Calories: Towards an Automated Mobile Vision Food Diary. ICCV.
- Rother, C., Kolmogorov, V. ve Blake, A. (2004). "GrabCut": Interactive Foreground Extraction Using Iterated Graph Cuts. SIGGRAPH.
- Sanatbyek, A. ve ark. (2025). A Multitask Deep Learning Model for Food Scene Recognition and Portion Estimation: the Food Portion Benchmark (FPB) Dataset. IEEE Access, 13. doi:10.1109/ACCESS.2025.3603287
- Thames, Q. ve ark. (2021). Nutrition5k: Towards Automatic Nutritional Understanding of Generic Food. CVPR. <https://arxiv.org/abs/2103.03375>
- Tschannen, M. ve ark. (2025). SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features. <https://arxiv.org/abs/2502.14786>
- Tversky, A. ve Kahneman, D. (1974). Judgment under Uncertainty: Heuristics and Biases. Science, 185.
- Yang, L. ve ark. (2024). Depth Anything V2. NeurIPS. <https://arxiv.org/abs/2406.09414>
