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

**FPB üzerinde nicel değerlendirme** (tabak bulma oranı, Spearman(alan, gram), ham piksel baseline): #21, FPB yükleyicisi
(#8) bekleniyor.

## Sınırlılıklar

- Tabak dairesel ve tek renkli varsayılıyor; kare, desenli veya çok renkli tabaklarda kenar ve renk referansı bozulabilir.
- Alan oranı hacim değildir: yemeğin yüksekliği (pilav yığını ↔ ince dilim) görünmez. Bu farkı M3'ün sınıf başına
  öğrendiği katsayılar ve kullanıcı düzeltmeleri karşılar.
- Tabak çapı varsayılan 26 cm ya da kullanıcı ayarı; derinlikten çap tahmini stretch hedefi (#35).
- Görüntüde tek tabak/tek yemek varsayılıyor; çoklu yemek stretch hedefi (#36).
