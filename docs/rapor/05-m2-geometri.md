# M2 — Tabak ve yemek geometrisi

_Sahibi: Rol B_

Amaç: tek fotoğraftan, model eğitmeden, porsiyon büyüklüğüyle ilişkili birkaç özellik çıkarmak
(`contracts/geometry_features.schema.json`): tabak bulundu mu, kap türü (tabak / kase / yok), eğim,
log(yemek alanı / tabak alanı), tabağın görüntüdeki göreli boyutu. Bu özellikler M3'ün kişisel gramaj modeline girer.

## Yöntem

Python prototipi `ml/src/kalori/m2_geometry/features.py`, cihazdaki karşılığı `app/lib/m2_geometry/geometry.dart`
(opencv_dart). İki uygulama aynı adımları ve sabitleri izler.

1. **Tabak adayları** (uzun kenar 640 piksele küçültülmüş görüntüde), iki kaynaktan:
   - *Kenar tabanlı:* Canny (eşikler görüntünün medyan parlaklığından), konturlara elips uydurma. Her aday, elips
     çevresindeki 180 noktanın ne kadarının gerçekten kenar üstünde olduğuyla (kenar desteği), göreli boyutuyla ve
     görüntü merkezine yakınlığıyla puanlanır.
   - *Bölge tabanlı:* Lab renginde k-means (k = 3 ve 4). Büyük, içinde delik olan (tabaktaki yemek delik bırakır) ve
     uydurulan elipsle örtüşmesi (IoU) ≥ 0,86 olan bölgeler aday olur. Kenarın zayıf olduğu durumları (renkli
     tabak, ahşap masa, kadrajdan taşan tabak) bu yol yakalar.
   - Dikdörtgene benzeyen adaylar elenir (kontur alanı / en küçük döndürülmüş dikdörtgen > 0,90; elips ≈ 0,79,
     yuvarlatılmış köşeli tepsi ≥ 0,96). FPB'de tepsi kenarı tabak sanılıyordu.
   - Adaylar puana göre sıralanır, birbirine çok yakın olanlar tekilleştirilir; en iyisi tabaktır.
2. **Eğim:** zayıf perspektif varsayımıyla dairesel tabak elips olarak görünür; eğim = arccos(b / a).
3. **Yemek maskesi** (320 piksel, GrabCut): referans renk, tabak kenarındaki halkanın Lab medyanıdır.
   - Yemek tohumu: referanstan renkçe uzak pikseller. Parlaklık farkının ağırlığı düşük (0,15) tutulur; gölge
     çoğunlukla koyulaşmadır, renk az değişir.
   - Koyu ve dokulu yemek (üzüm, pirinç) için ikinci yol: parlaklık da sayılır ama yalnızca dokulu (yerel std > 14)
     bölgelerde; gölge pürüzsüzdür.
   - Bu tohumlarla GrabCut, ardından küçük parçalar atılır. Maske tabağın %1'inden küçük çıkarsa (beyaz tabakta beyaz
     yemek) esnek eşikle bir kez daha denenir.
4. **Kap türü:** tabakla eş merkezli, belirgin biçimde küçük (0,55–0,88) ikinci bir elips varsa ve bu elipsin iki
   yanındaki renk aynıysa (aynı malzeme) kase iç çeperi sayılır. Yuvarlak yemek (domates, simit) de iç elips verir,
   ama iki yanı farklı renktedir.
5. **Alan oranı** görüntü uzayında hesaplanır: zayıf perspektifte afin dönüşüm alan oranını korur, bu yüzden
   tabağı düzeltmeye (homografi) gerek yoktur.

**Python ↔ Dart eşliği.** İki taraf da deterministik olsun diye prototipte iki değişiklik yapıldı: OpenCV'nin
rastgele başlangıçlı k-means'i yerine iki dilde birebir aynı yazılmış küçük bir k-means (parlaklık sırasıyla başlatma),
OpenCV'nin çokgen elips çizimi yerine analitik elips maskesi. 24 gerçek fotoğrafta sonuçlar değişmedi.
GrabCut'ın içindeki rastgele başlangıç opencv_dart'tan tohumlanamıyor; etkisi ölçüldü (8 farklı tohumda
log alan oranı ±0,01). Golden test (`contracts/examples/m2_geometry_golden.json`, 3 sahne) Dart çıktısını Python'la
karşılaştırır; Windows'ta üç sahnede de Dart ve Python sonuçları birebir aynı çıktı.

## Sonuçlar

**Sentetik sahneler** (`ml/tests/m2_scenes.py`: dokulu masa, tabak gölgesi, ışık gradyanı, düzensiz ve dokulu
yemek; gerçek alan bilinir), 5 sahne, eğim 20°–60°, yemek oranı %8–%45:

| Ölçüt | Ortalama mutlak hata | En kötü |
|---|---|---|
| Eğim | 0,13° | 0,16° |
| log(yemek / tabak alanı) | 0,010 (~%1 alan) | 0,024 |

Kase sahnesi kase olarak bulunuyor. log alan oranı porsiyonla monoton artıyor (yemek oranı 0,10 / 0,20 / 0,35 / 0,50
→ −2,28 / −1,60 / −1,05 / −0,70).

**Gerçek fotoğraflar** (ECUSTFD'den 24 fotoğraf, görsel kontrol): üstten çekilmiş 20 fotoğrafın 18'inde tabak bulundu.
Yandan çekilmiş 4 fotoğrafın hiçbirinde bulunamadı; yöntem tabağın elips olarak tam göründüğünü varsayıyor.
Gözlenen hatalar: koyu gölgenin yemeğe katılması (birkaç fotoğrafta), beyaz tabakta beyaz yemeğin kısmen kaçırılması.

**Süre:** Python, masaüstü CPU (2 çekirdek): üstten fotoğrafta medyan ~210 ms; yandan fotoğraflarda 1 s'ye kadar
(çok sayıda aday). Telefon süreleri: #5.

### Food Portion Benchmark (FPB) değerlendirmesi

FPB (ISSAI, 2025): 138 Orta Asya yemeği, laboratuvarda tartılmış bileşen ağırlıkları, kutu etiketleri. Test etiketleri
gizli olduğundan **val** bölümü kullanıldı: 2351 fotoğraf, 5723 bileşen (fotoğraf başına 2,4; tek bileşenli fotoğraf %31),
107 sınıf. Kod: `ml/src/kalori/m2_geometry/eval_fpb.py`, yükleyici `ml/src/kalori/data/fpb.py`.

Veri setinin yapısı sonucu belirliyor: her sınıf **3 porsiyon** (küçük / orta / büyük) içeriyor ve her porsiyon ~12 kez,
1 üstten + 4 yandan açıyla, çoğunlukla bir tepsinin üstünde ve yanında başka kaplarla fotoğraflanmış.

- **Tabak bulma: %24.** Tahmini eğim çeyrekleri 15° / 45° / 58°; fotoğrafların çoğu çok yatık yandan çekim.
- Ölçütler: Spearman(log gram, özellik) fotoğraf düzeyinde ve sınıf içinde (medyan); **porsiyon sıralama doğruluğu** —
  her porsiyonun (aynı gram) tüm açılardaki özellik ortalamasıyla, sınıf içindeki porsiyon çiftlerinin doğru sıralanma
  oranı (şans = 0,5).
- Karşılaştırılanlar: *ours* = log(yemek alanı / tabak alanı) (M2'nin M3'e verdiği özellik); *ours_box* = aynı özellik,
  tabak olarak bileşenin etiket kutusunu içeren aday elips seçilerek (uygulamadaki kullanımı taklit eder: kullanıcı
  ölçmek istediği tabağı çeker); *ham piksel* = log(yemek alanı / görüntü alanı); *etiket kutusu* = log(elle çizilmiş
  kutunun alanı) — cihazda yok, yalnızca referans.

| Özellik | Spearman, sınıf içi medyan | Porsiyon sıralama (sınıf sayısı) |
|---|---|---|
| ours | 0,06 | 0,58 (103) |
| ours_box | 0,14 | 0,55 (55) |
| ham piksel | 0,15 | 0,54 (103) |
| etiket kutusu (referans) | 0,29 | 0,82 (103) |

**Sonuç: FPB'de geometrik alan oranı aynı yemeğin porsiyonlarını şans düzeyinin pek üstünde ayırt edemiyor**; doğru tabak
seçildiğinde de (ours_box) durum değişmiyor. Gözlenen nedenler:
- *Kap aynı, doluluk farklı:* FPB porsiyonlarının çoğu aynı kâse/bardak/tabakta, farklı yükseklikte. Üstten görünen
  alan oranı yüksekliği göremez (Sınırlılıklar).
- *Açı:* yandan çekimde tabak çok basık ya da kısmen kapalı; tabak çoğu fotoğrafta bulunamıyor.
- *Sahne:* tepsi, peçete, cetvel ve satranç tahtası işareti yemek maskesine karışıyor; çok kaplı sahnelerde M2'nin tek
  tabak varsayımı tutmuyor (#36).
- Etiket kutusunun bile 0,82'de kalması, bu veri setinde porsiyon farkının açı/uzaklık değişiminin yanında küçük olduğunu
  gösteriyor.

Uygulamanın kullanım koşulu (tek tabak, üstten ya da hafif eğik çekim) FPB'de neredeyse hiç yok: tabağı bulunmuş,
eğimi < 30° ve tek bileşenli yalnızca 19 bileşen var. Bu koşulda değerlendirme için tartılı kendi fotoğraflarımız
gerekiyor (demo, #40). Sistemin geri kalanı için anlamı: M3 geometriye düşük ağırlık vermeli; kişiselleştirme asıl olarak
kullanıcı düzeltmelerinden öğrenir.

### Derinlik (#35)

**Model:** Depth Anything V2 Metric Indoor Small (24,8 M parametre, Apache-2.0; büyük sürümler CC-BY-NC olduğu için
kullanılmadı). Tek fotoğraftan metre cinsinden derinlik verir. Kod: `ml/src/kalori/m2_geometry/depth_scale.py`.

**1) Derinlikten tabak çapı (ölçek): olumsuz.** Çap ≈ 2a · Z / f (Z: tabak kenarının uzaklığı, f: odak uzaklığı).
Doğrulama FPB'deki satranç tahtası işaretiyle yapıldı: gerçek kare kenarı 1,19 cm (aynı düzlemdeki cetvelden okundu).
Yanlış algılamalar ayıklandıktan sonra derinlikten hesaplanan kare (`eval_depth.py`, 300 fotoğraf):

| Kamera | Örnek | Hesaplanan kare | Sapma | Dağınıklık (IQR / medyan) |
|---|---|---|---|---|
| iPhone | 34 | 1,75 cm | 1,5 kat | %25 |
| RealSense | 63 | 2,92 cm | 2,5 kat | %29 |

Model masa üstü mesafede uzaklığı sistematik olarak fazla tahmin ediyor (oda ölçeğinde eğitildi), sapma kameraya göre
değişiyor ve aynı düzenekte bile ±%25–30 dağınık. Çapta %25 hata alanda ~%50 demek; sabit varsayılan çapın (26 cm)
hatası ise kullanıcı aynı tabakları kullandıkça sabit kalır ve M3 tarafından öğrenilir. **Ölçek için kullanılmıyor.**
(FPB fotoğraflarında EXIF yok; odak 26 mm eşdeğeri varsayıldı. Telefonda EXIF olur, ama modelin kendi hatası kalır.)

**2) Derinlikle yemek yüksekliği ve hacmi: olumlu.** Tabak kenarı halkasındaki noktalar 3B'ye taşınıp tabak düzlemi
uydurulur (sağlam SVD); her yemek pikselinin düzlemden yüksekliği ölçülür. Hacim tabak çapının küpüne bölünür: modelin
ölçek hatası (uzaklığı k kat yanlış tahmin) hacmi de çapın küpünü de k³ değiştirdiği için **sadeleşir**. Yemek maskesi
de derinlikten alınır: tabağın içinde, düzlemden tabak çapının %2'sinden yüksek pikseller (renk maskesine göre yandan
çekimde tabağa taşmaz). Sentetik 3B sahnelerde (15°–55° eğim) hacim gerçeğin %1–8'i içinde.

FPB val, tabağı bulunan 1181 bileşen, 78 sınıf (`eval_volume.py`; tümü aynı bileşen kümesinde):

| Özellik | Porsiyon sıralama (şans 0,5) | Spearman, sınıf içi medyan |
|---|---|---|
| Alan oranı, görüntüde (bugünkü M2) | 0,51 | 0,07 |
| Yükseklik, renk maskesi | 0,64 | 0,18 |
| **Hacim, derinlik maskesi** | **0,65** | **0,23** |
| Alan, derinlik maskesi (düzlemde) | 0,63 | 0,23 |
| Hacim, tabana göre derinlik maskesi (her zaman) | 0,60 | 0,23 |
| Hacim, kenara göre; boşsa tabana göre (**uygulama**) | 0,64 | 0,23 |
| Etiket kutusu (referans, cihazda yok) | 0,65 | 0,39 |

Derinlikli hacim, alan oranının şans düzeyindeki sıralamasını etiket kutusunun düzeyine çıkarıyor. Fark ~230 porsiyon
çiftinde ~0,13, istatistiksel belirsizliğin (~±0,03) ~4 katı. Derinlik maskesinin eşiği (çapın %0,5–5'i) sonucu
belirsizlik düzeyinden fazla değiştirmiyor. Kâse/bardakta doluluk için denenen işaretli yükseklik katkı vermedi (0,59).
Sınır: sonuç yalnızca tabağı bulunan bileşenler için (%21); FPB'nin yandan ve çok kaplı sahneleri kapsamı düşürüyor.

**Taban düzeltmesi (iPhone denemesinden).** Yükseklik, kenar halkasına uydurulan düzleme göre ölçülüyor. Gerçek
tabaklarda kenar, yemeğin durduğu tabandan 1–3 cm yüksektir; yassı bir yemek (pilav, makarna, sote) bu düzlemin altında
kalır ve derinlik maskesi boş çıkar. iPhone ölçümünde tabak bulunduğu ve derinlik modeli çalıştığı hâlde hacmin `null`
dönmesinin nedeni buydu (kenarı 2 cm yüksek sentetik tabakta yeniden üretildi). Taban, tabağın iç kısmındaki (elipsin
%80'i) yemeksiz piksellerin medyan yüksekliği olarak ölçülebiliyor ve yükseklik ona göre alınınca sentetik tabaklarda
hacim gerçeğin ±0,5'i (log) içinde. Ancak **her zaman** tabana göre ölçmek FPB'de sıralamayı bozdu (derinlik maskesiyle
hacim 0,65 → 0,60; tabloda): kâsede taban görünmüyor, iç duvar ölçülüyor; renk maskesi zayıf olduğunda yemek "yemeksiz" sayılıyor.
Bu yüzden uygulama kenara göre derinlik maskesini kullanır, yalnız o **boşsa** tabana göre olanı (`vdm_`); FPB'de
kenara göre sonucu olan bileşenler değişmez (uygulamanın değeriyle sıralama 0,64, tablo).

**Cihaz modeli.** Depth Anything V2 Metric Indoor Small LiteRT'ye dönüştürüldü (`export_depth.py`; sabit girdi 392×518,
dikey fotoğraf döndürülür). fp32 dönüşüm PyTorch sarmalayıcısıyla aynı (en büyük göreli fark 4·10⁻⁶).

| Format | Boyut | Süre (masaüstü CPU, 4 iş parçacığı) |
|---|---|---|
| fp32 | 99,5 MB | 558 ms |
| fp16 | 51,3 MB | 438 ms |
| **dyn8** | **27,9 MB** | **315 ms** |

FPB val'in ilk 1000 görüntüsünde (486 tabaklı bileşen, 54 sınıf) porsiyon sıralama: hacim (derinlik maskesi) PyTorch
0,61, fp16 0,61, dyn8 0,66; yükseklik 0,65 / 0,64 / 0,65. Farklar bu örneklemin belirsizliği (~±0,05) içinde.
Derinlik haritaları doğrudan karşılaştırıldığında (`compare_depth.py`, 386 görüntü) ölçek ayıklanmış log farkının
medyanı dyn8'de %4,8, fp16'da %4,8: fark nicemlemeden değil, cihaz modelinin daha düşük girdi çözünürlüğünden
(PyTorch kısa kenarı 518 px'e büyütür, cihaz 392 px kullanır). Cihazda **dyn8** kullanılıyor. Hacim hesabının Dart portu
(`app/lib/m2_geometry/depth.dart`) Python ile ~10⁻⁸ farkla aynı (golden test).
Uygulamada `OpenCvGeometryEstimator(depthModelPath: …)` derinliği tabak bulunduğunda çalıştırır ve sözleşmenin isteğe
bağlı `log_volume_ratio` (= derinlik maskesiyle hacim / çap³, log) ve `depth_log_area_ratio` alanlarını doldurur;
model yoksa ya da hata verirse bu alanlar null kalır, geri kalan geometri değişmez.

### Çoklu kap (#36)

Bir fotoğrafta birden çok kap (ör. çorba + pilav + salata) olduğunda her kap ayrı ele alınır: tabak adayları puana
göre sıralanır, ilki her zaman tek tabaklı akışın tabağıdır; ek bir aday, puanı en iyinin en az yarısı ve alanı en az
%15'i ise ve seçilenlerle iç içe değilse (merkezi diğerinin içinde değil; kasenin iç çeperi böyle elenir) alınır, en
fazla 4 kap (`select_plates`). Her kap için kırpma kutusu (M1'e ayrı ayrı verilir), kap türü, alan oranı ve eğim
hesaplanır (`extract_plates`; Dart: `extractPlates`, golden'da üç kaplı sahne).

Sentetik sahnelerde (2–3 kap, 0°–45° eğim) her kap bulunuyor, kap türü doğru, alan oranı gerçeğe ±0,02; tek tabaklı
sahnelerde (tepsi, peçete dahil) fazladan kap çıkmıyor. FPB val'de (2351 görüntü, 5723 bileşen; 1617 görüntüde birden
çok bileşen), bileşenin kutusu seçilen bir kabın içine düşüyorsa "kapsanmış" sayılarak (`eval_multi.py`):

| Seçim | Bileşen kapsanan | Çok bileşenli görüntüde kapsanan | ≥2 ayrı kap bulunan çok bileşenli görüntü | Kap | Boş kap |
|---|---|---|---|---|---|
| Tek (önceki akış) | 0,168 | 0,138 | 0,000 | 1338 | 450 |
| **Çoklu** | **0,199** | **0,172** | **0,069** | 1649 | 599 |
| Tüm adaylar (üst sınır) | 0,228 | 0,202 | 0,118 | 3306 | 2100 |

Çoklu seçim kapsamayı %18 artırıyor ve tüm adayların getirebileceği kazancın yarısını, onların eklediği yanlış kapların
yalnız onda biriyle alıyor (eklenen 311 kabın ~%48'i boş). Mutlak düzey düşük: FPB'nin çok yemekli görüntüleri çoğunlukla
yandan çekilmiş tepsiler ve kare tabaklar; ikisinde de tabak bulunamıyor (bkz. Sınırlılıklar). Tek kapta birden çok yemek
(aynı tabakta pilav + et) ayrılmıyor.

Uygulamada (`OpenCvPlateSplitter`, `MealFlow.runPhoto`): fotoğrafta en az iki ayrı kap varsa kullanıcıya "N ayrı kap
buldum, her birini ayrı öğün olarak kaydedeyim mi?" diye sorulur. Evet derse her kap kırpılıp ayrı bir fotoğraf olarak
ajandan geçer (M1 → M2 → M3 → soru → kayıt); kırpmada o kap baskın olduğu için tek tabaklı akış değişmeden çalışır.
Hayır derse fotoğraf tek öğün olarak işlenir. Bir kapta vazgeçilirse öncekiler kayıtlı kalır.

## Sınırlılıklar

- Tabak dairesel ve tek renkli varsayılıyor; kare, desenli veya çok renkli tabaklarda kenar ve renk referansı bozulabilir.
- Alan oranı hacim değildir: yemeğin yüksekliği (pilav yığını ↔ ince dilim) ve kaptaki doluluk seviyesi (çorba, içecek)
  görünmez. FPB sonucu bunun pratikte büyük bir sınır olduğunu gösteriyor. Bu farkı M3'ün sınıf başına öğrendiği
  katsayılar ve kullanıcı düzeltmeleri karşılar.
- Yandan çekimde tabak bulunamıyor; uygulama kullanıcıyı üstten ya da hafif eğik çekmeye yönlendirmeli.
- Tabak çapı varsayılan 26 cm ya da kullanıcı ayarı; derinlikten çap tahmini denendi, masa üstünde güvenilir değil (#35).
- Derinlik modeli telefona 28 MB ek indirme ve fotoğraf başına birkaç yüz ms getirir (masaüstünde 315 ms; telefon: #5).
- Birden çok kap ayrılıyor (#36), ama aynı kaptaki birden çok yemek ayrılmıyor; kare tabaklar bulunmuyor.
