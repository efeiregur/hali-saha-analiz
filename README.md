# Halı Saha Analiz

Tek kameradan çekilmiş bir videoda oyuncuları ve topu izler. Sabit kamera için saha sınırını tanımladığında oyuncuların ayak noktalarını 2D haritaya taşır. Çıktıda maç videosu, ısı haritası, takip tablosu ve top kayıtları birlikte yer alır.

## Örnek çıktılar

Analiz videosu: oyuncular takım renkleri ve numaralarıyla, top sarı halkayla işaretlenir. Sağda 2D taktik görünüm ve topa sahiplik paneli yer alır.

![Analiz videosu](output_videos/ornekler/analiz_videosu_v4.jpg)

Maç raporu: video, konum yoğunluğu, top takibi, sahiplik, pas ve top kaybı olayları ile oyuncu tablosu.

![Maç raporu](output_videos/ornekler/rapor_v4.jpg)

![Sahiplik ve olaylar](output_videos/ornekler/sahiplik_olaylar_v4.jpg)

Kontrol paneli: köşeleri görünmeyen kameralarda saha sınırı ve referans noktaları elle işaretlenir. Beyaz kesikli çizgiler hesaplanan sahayı gösterir.

![Kontrol paneli](output_videos/ornekler/panel_kalibrasyon_v4.jpg)

## Kurulum (macOS, Apple Silicon)

Python 3.11–3.13 gerekir. Projeyi klonladıktan sonra proje dizininde `bash Baslat.command` çalıştır. İlk açılışta `requirements-mac.txt` ile yerel Python ortamı hazırlanır. Panel açıkken Terminal'i açık tut.

Model ağırlıkları ve videolar ayrı paylaşılır. V4 + Ball V2 için `models/PitchVision_V4.pt` ve `models/ball_v2.pt` dosyalarını ekle. Maç kliplerini `input_videos/` altına yerleştir. Hazır gösterim için ayrıca örnek analizleri `output_videos/` altına kopyala ve `DEMO.html` dosyasını aç.

## Kurulum (Windows)

Python 3.11 veya üstü gerekir. Windows'ta Python 3.13 ile test edildi. PowerShell'de projeyi kurmak istediğin klasöre geç ve şunları çalıştır:

```powershell
git clone https://github.com/efeiregur/hali-saha-analiz.git
Set-Location hali-saha-analiz
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Model ağırlıkları, maç videoları, veri setleri ve analiz çıktıları boyutları nedeniyle repoda yok. Bunları proje sahibinin paylaştığı Drive klasöründen indir:

1. Model dosyasını (`best.pt` veya `PitchVision_V4.pt`) `models/` klasörüne koy.
2. Analiz etmek istediğin MP4 videoları `input_videos/` klasörüne koy.

Kendi modelini kullanacaksan sınıflar `player` ve `ball` olarak adlandırılmalı. Sınıf sırası önemli değil. Eski modellerdeki `goalkeeper` oyuncu sayılır, `referee` ayrı tutulur ve takibe katılmaz.

## V4 ve Ball V2 ile birlikte analiz

`models/PitchVision_V4.pt` ve `models/ball_v2.pt` mevcutsa panelde **V4 oyuncu + Ball V2** seçeneği görünür. Tek sınıflı dosya, Colab'dan inen `PitchVision_Ball_V2.zip` içindedir. Mevcut oyuncu ağırlıklarını koru. Panelde eski modeller ayrı ayrı seçilebilir.

V4 oyuncuları seçilen giriş boyutunda işler. Ball V2'nin girişi 1280'dir. Tek kamerada top takibi 0,20 güvenle başlar. Hareketle uyuşan daha zayıf adaylar takibi sürdürebilir. Standart taramada V2'nin 0,20'yi geçen bir adayı yoksa V4'ün en az 0,40 güvenli top kutuları değerlendirilir. Bölgesel taramada Ball V2 tüm görüntüye ek olarak uzak bölgedeki dört örtüşen parçayı tarar. Bu işlem özellikle CPU'da zaman alır. Model dosyaları, giriş boyutları ve parça taramasının etkinliği `ozet.json` içinde kayıtlıdır.

```powershell
.\.venv\Scripts\python.exe main.py --input 23911040 --start 9 --seconds 2 --model models/PitchVision_V4.pt --ball-model models/ball_v2.pt --imgsz 1280
```

## Çalıştırma

Windows'ta **Baslat.cmd**, macOS'ta **Baslat.command** dosyasını aç. Yerel kontrol paneli tarayıcıda açılır ve terminal penceresi açık kaldığı sürece çalışır. Tarayıcı açılmazsa terminalde görünen adresi kopyalayıp tarayıcıya yapıştır. İşin bitince terminalde Ctrl+C ile kapat.

1. Listeden videoyu ve tespit modelini seç. V4 modeli (PitchVision_V4.pt) seçilirse model girişi 1280 olur. Videonun kamera profili varsa saha sınırı sarı çizgiyle gösterilir. Profili yoksa **Sahayı elle işaretle** ile tanımla (bkz. Kamera kalibrasyonu).
2. Uzun kayıtlarda önce ilk 5 saniyeyi dene.
3. **Analizi başlat** düğmesine bas. İşlem bitince **Son raporu aç** veya **Videoyu izle** bağlantısına tıkla.
4. Rapor tablosunda bir oyuncu numarası seçince video o oyuncunun ilk göründüğü ana gider ve konumları ısı haritasında gösterilir.

İki modeli karşılaştırırken aynı videoyu, süreyi ve çözünürlüğü seç. Topun işaretlendiği kare sayısı tek başına doğruluğu göstermez.

Önceki analizler `output_videos/` klasöründe tutulur. Hepsinin listesi için paneldeki **Maç raporları** düğmesini kullan ya da `output_videos/raporlar.html` dosyasını aç. Panel yalnızca kendi bilgisayarında çalışır ve videolar hiçbir dış servise yüklenmez.

## Topun yeniden bulunması

Ekspres ve sabit maç kameralarında V4 + Ball V2 seçiliyken güvenilir ölçümlerden topun açık renkli olduğu anlaşılırsa kısa kayıplarda son hareket yönü, cismin boyutu ve çevresindeki kontrast kontrol edilir. Yakın bölgede model ayrıca son konumun çevresine bakar. Yalnızca şekil ve hareketle bulunan konumlar tahmin olarak gösterilir. Bu kareler tek başına yeni pas veya top kaybı oluşturmaz.

## Çift kamera denemesi

`CiftKamera.cmd` iki açının 04:40–04:46 kesitini açar. Kısa video yoksa önce üretir. PowerShell'de `.\CiftKamera.cmd tam` komutu 04:30–05:30 bölümünü işler.
İki görüntü `input_videos` içinde, bulunamazsa İndirilenler'de `full_match_cam1.mp4` ve
`full_match_cam2.mp4` adlarıyla aranır. İki model de gereklidir. İki sabit açı, kalelerin yönü ve 7'şer kişilik kadrolar bu bölüme özgü.
Yeni bir sahada `halisaha/dual.py` içindeki referans noktaları yeniden ölçülmeli.

PowerShell'de bir dakikalık analizi yeniden üretmek için aşağıdaki komutları sırasıyla çalıştır.
İlk komut video ve model değişmediğinde önceki tespitleri kullanır. İkinci komut
yalnızca bu denemenin sonuçlarını yeniler.

```powershell
.\.venv\Scripts\python.exe -m halisaha.dual_source
.\.venv\Scripts\python.exe -m halisaha.dual_render
```

Bir dakikalık sonuçlar `output_videos/CiftKamera_V2/` altında tutulur. Altı saniyelik deneme `kisa/` altındadır. Kısa videoyu yeniden çizmek için `.\.venv\Scripts\python.exe -m halisaha.dual_render --short` çalıştır. Önceki `CiftKamera/` klasörü korunur. `pilot.mp4` iki açıyı ve
ortak haritayı, `olcum.csv` her örneğin zaman damgalarını ve takip sayılarını,
`oyuncular.csv` takım içi sanal numaraları ve normalize konumları,
`ozet.json` eşleme ve karşılaştırma sonuçlarını içerir.

İki kamerada da 160 ms aralıkla tespit yapılır. Oyuncular 1280 piksel genişlikteki karede,
top ise ek olarak karenin uzak üst şeridinde parçalarda aranır (`halisaha/ball_tiles.py`).
Zaman farkı, iki kameranın oyuncu konumlarının en iyi örtüştüğü kaymadan tahmin edilir.
Kısa kesitte, aynı kaynakların ve V4 dosyasının zaman damgaları eşleşiyorsa bir dakikalık ölçümün kamera farkı kullanılır. Oyuncular saha konumu ve yelek rengiyle bire bir eşleşir. Kamera başına oyuncu sayısı, ortak kadroda o kameranın desteklediği oyuncuları gösterir. Kamera başına top adayı yalnızca o açıdaki zaman dizisinden gelir. Ortak top takibinde iki kamerada yakın konumlu adaylar birleştirilir. Önceki hareket, yeni konum ve çevredeki ölçümler birlikte değerlendirilir.
Her takımda 1 kaleciyi gösterir. Numaralar formadan okunmaz. Video 25 kare/sn
oynar ve kısa boşlukları yumuşatır. Tablolarda yalnızca doğrudan ölçümler sayılır.
14 oyuncuya konum atanması kimliklerin doğruluğunu garanti etmez. Top yüzdesi,
konum ve hareket filtresini geçen aday bulunan ölçümlerin oranıdır.

## Proje yapısı

| Yol | İçerik |
| --- | --- |
| `main.py` | Komut satırından analiz |
| `panel.py`, `panel.html` | Yerel kontrol paneli (Baslat.cmd bunu açar) |
| `report.html` | Her analizde üretilen rapor sayfasının şablonu |
| `cameras.json` | Kayıtlı kamera ve saha profilleri |
| `halisaha/detection.py` | YOLO tespiti, oyuncu ve top adaylarını ayıklama |
| `halisaha/tracking.py` | Oyuncu ve top takibi |
| `halisaha/roster.py` | 7'ye 7 kadro ve numara ataması |
| `halisaha/smoothing.py` | Konum yumuşatma ve takip onarımı |
| `halisaha/teams.py` | Yelek rengine göre takım ayrımı |
| `halisaha/pitch.py` | Kamera görüntüsünden 2D sahaya dönüşüm ve kalibrasyon |
| `halisaha/possession.py` | Topa sahiplik, pas ve top kaybı |
| `halisaha/motion.py` | Hız ve mesafe |
| `halisaha/stats.py` | CSV, özet ve rapor üretimi |
| `halisaha/overlay.py` | Analiz videosundaki çizimler ve paneller |
| `halisaha/video.py` | Video yazma |
| `halisaha/catalog.py` | Tüm maç raporlarının listesi |
| `halisaha/ball_tiles.py` | Tam karede ve uzak bölgede top arama |
| `halisaha/ball_recovery.py` | Kısa süreli top kayıplarında yerel arama |
| `halisaha/camera_profiles.py` | Sabit kameraların saha profilleri |
| `data_prep/` | Veri seti hazırlama ve ön etiketleme betikleri |
| `training/` | Colab eğitim defterleri |
| `tests.py` | Birim testleri |

## Komut satırı

Proje kökünde PowerShell ile çalıştır. `-i` ile video dosyasını veya dosya adının sonundaki kodu ver. Aşağıdaki kodlar örnektir. `--list` kendi videolarının kodlarını gösterir. Video verilmezse örnek klip (kodu 23911040) klasördeyse o, yoksa en küçük MP4 seçilir.

```powershell
.\.venv\Scripts\python.exe main.py --list
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe main.py -i 23911040 --start 9 --seconds 6 --imgsz 960
.\.venv\Scripts\python.exe main.py -i mac1 --seconds 5 --no-map
.\.venv\Scripts\python.exe main.py -i mac2 --seconds 5 --bib green
.\.venv\Scripts\python.exe -m halisaha.catalog
```

- `--input` dosya yolu veya video kodu kabul eder. `--output` yeni bir klasör belirtir. Önceki analizler korunur.
- `--bib` için yellow, orange, green, red, blue ve none seçenekleri var. Özel olarak girilmezse kamera profilindeki değer kullanılır.
- `--device cpu` işlemciyi, `--device 0` uygun CUDA kurulumu varsa ilk ekran kartını kullanır.
- `--pitch-m EN BOY` saha genişliği ve uzunluğunu metre cinsinden alır. Hız ve mesafe yalnızca kalibre edilmiş sahada ve iki ölçü verildiğinde üretilir. Sonuçlar yaklaşık değerlerdir.
- `--model` farklı ağırlık dosyası seçer. Özel model dosyalarını güvendiğin bir kaynaktan al.

## Kamera kalibrasyonu

cameras.json dosyasında sekiz kısa klip ve mac2 için yaklaşık profiller bulunur. Profil seçimi dosya adının sonundaki koda bağlıdır. Sabit görüntüde değişen kamera açısı, kırpma veya yakınlaştırma, eski profili geçersiz kılar. mac1 hareketli yayın olduğu için varsayılan harita kapalıdır. Kamera hareketi otomatik algılanmaz.

`full_match_cam1.mp4` ve `full_match_cam2.mp4` için tekli ve çiftli analiz aynı saha referanslarını kullanır. Tekli analizde **Otomatik** ve **Kamera profiline göre** seçenekleriyle kırmızı yelekliler kırmızı, diğer takım mavi halkayla gösterilir. Tekli analizde elle kaydedilen profil önceliklidir. Saha sınırı tanımlandığında top kutusunun alt orta noktası sınır dışında kalıyorsa o aday takip ve istatistiklere girmez. Saha içinde birden çok top varsa bu filtre tek başına oyun topunu ayırt edemez.

**Otomatik** seçeneği kamera profilini dosya adından bulur. `ekspres hali saha video 1.mp4` ve `ekspres hali saha video 2.mp4` aynı Kamera 2 profilini kullanır. Sondaki sayı klip sırasıdır. Yeni kesitleri kaydederken `full_match_cam2_41m20s-41m40s.mp4` örneğindeki biçimi kullan. Kamera 1 için dosya adını `full_match_cam1_` ile başlat. Kadrajı değiştirdiysen sınırları yeniden işaretle.

Tek kamera analizinde sarı halka saha içinde tespit edilen topu, gri halka kısa süreli konum tahminini gösterir. Çizginin hemen dışında art arda hareket eden bir top adayı varsa ve saha içinde top takip edilmiyorsa turkuaz halka görünür. Bu aday taktik haritaya ve pas hesabına girmez. Bu süre boyunca topa sahiplik belirsiz sayılır. Sabit yedek toplar için halka çizilmez.

Yeni bir sabit kamerada panelden **Sahayı elle işaretle** seçeneğini kullan. Köşelerin hepsinin görünmesi gerekmez.

1. Sahanın görünen sınırına sırayla istediğin kadar nokta koy. Saha kadrajdan taşıyorsa görüntünün kenarına da nokta koy. Sonra **Sınır tamam** düğmesine bas.
2. Videoda bilinen bir saha noktasına tıkla, ardından küçük sahada bu noktanın karşılığını seç. Seçilebilecek noktalar dört köşe, orta çizginin iki ucu, orta nokta ve iki kalenin ortası. Üst kale, videoda uzakta kalan kaledir.
3. Üçü aynı çizgide olmayan en az 4 nokta gerekir. 5 veya daha fazla nokta seçilirse lens bükülmesi, 6 veya daha fazla noktada lens merkezi de otomatik hesaplanır. Önizlemedeki beyaz kesikli çizgiler hesaplanan sahayı gösterir. Videodaki çizgilerle örtüşmüyorsa **Geri al** ile yanlış noktayı kaldır.
4. **Bu kamera için kaydet** işaretliyse profil, video kodunun altında cameras.json dosyasına yazılır. Aynı kodlu video sonraki analizlerde bu profili otomatik kullanır.

Komut satırındaki eski seçim ekranı yalnızca dört köşe görünen kameralar içindir:

```powershell
.\.venv\Scripts\python.exe main.py -i yeni.mp4 --calibrate kameram.json
.\.venv\Scripts\python.exe main.py -i yeni.mp4 --calibration kameram.json --bib yellow
```

Komut satırındaki seçim ekranında sağ tık son noktayı geri alır, Enter kaydeder, Esc iptal eder. Dört köşe görünmüyorsa paneldeki işaretlemeyi kullan. Profilde size kaynak görüntünün boyutu, roi saha sınırı, anchors ise piksel x, piksel y, normalize saha x, normalize saha y sırasını izler. Uzak kale üstte, yakın kale alttadır. Geniş açılı kameralarda radial ve cy parametreleri yaklaşık lens düzeltmesini belirler.

## Çıktıları okuma

| Dosya | İçerik |
| --- | --- |
| analiz.mp4 | 1920×1080, H.264, kaynağın nominal FPS değeri ve ses olmadan maç görüntüsü |
| rapor.html | Video, seçilebilir ısı haritası, grup ve takip özetleri |
| oyuncular.csv | Kare, klip zamanı, takip ID, grup, kaynak, piksel ve saha konumları, yakınlık, isteğe bağlı hız ve mesafe |
| top.csv | Her karede topun durumu, güven puanı, konumu, uygun durumda en yakın oyuncu ve topa sahip takım ile oyuncu |
| ozet.json | Ayarlar, saha profili, süreler, 24×40 hücreli konum sayımları, sahiplik, pas ve top kaybı olayları |
| onizleme.jpg | Analizden seçilmiş örnek kare |

CSV zamanı işlenen kesitin başında sıfırlanır. Kaynak kareyi bulmak için start_frame eklenir. Saha koordinatları 0 ile 1 arasındadır. Grup 1 kırmızı (yelekli), 2 mavi, 0 belirsizdir. `id` ve `nearest_id` benzersiz takip kimlikleridir. `number` ve `nearest_number` takım içindeki numarayı, `keeper` kaleci tahminini gösterir.

## Topa sahiplik, pas ve top kaybı

Bir oyuncunun ayağı yaklaşık 0,1 saniye boyunca topa en yakın aday olduğunda top o oyuncuya geçer. Top havadayken veya kısa süre görünmezken sahiplik son dokunan takımda kalır. 3 saniye boyunca kimse dokunmazsa süre belirsiz sayılır. Top aynı takımdan uzakta duran bir oyuncuya geçerse pas, rakip takıma geçerse top kaybı yazılır. Sahiplik yüzdesi yalnızca iki takımın topa sahip olduğu süreler üzerinden hesaplanır. Videodaki sağ alt panel yüzdeyi, pas ve kayıp sayılarını ve son olayı gösterir. Raporda olay listesindeki zamana tıklamak videoyu o ana götürür.

Top tespitinin az olduğu kliplerde dokunuşlar kaçabilir, bu yüzden sayılar yaklaşık değerlerdir. Serbest takipte aynı oyuncu yeni bir takip kimliği aldığında, aynı noktadaki yeni kimlik pas sayılmaz.

## 7'ye 7 kadro

Sabit saha profili ve yelek rengi seçildiğinde varsayılan olarak açılır. Her takımın 1 numarası kaleciye, 2–7 numaraları saha oyuncularına ayrılır. Numaraları yazılım atar, formadan okumaz. Ayrı analizlerde aynı kişiye farklı numara atanabilir. Başka kadro büyüklükleri veya oyuncu değişiklikleri için **Serbest takip** seç ya da komuta `--no-roster` ekle.

En çok oyuncunun net biçimde ayrıldığı kareden başlayarak ileri ve geri eşleştirme yapılır. Kaleciler belirlenirken iki kale çevresinde geçirilen süre, takım seçiminde klip boyunca gözlenen yelekler kullanılır. Kapanma sonrasında gövde, şort ve bacak renkleri karşılaştırılır. Bir oyuncu yeterince görünmüyorsa numarası boş kalabilir. Benzer kıyafetler, saha kalibrasyonu ve uzun kapanmalar hatalı eşleşmeye yol açabilir.

### Algoritma ve sınırlar

- İlk geçişte seçilen modeller her kareyi işler. Takipçi yaklaşık 0,24 saniyelik bir pencereyle kısa kayıpları doldurur. Geçici dosyaya kutular ve top konumları yazılır. İkinci geçişte özgün kareler tekrar okunur ve sonuçlar çizilir. Tüm video belleğe alınmaz. Çizim tamamlandığında ya da işlem iptal edildiğinde geçici kayıt silinir.
- SciPy ile iki aşamalı eşleştirmede hareket, kutu örtüşmesi ve gövde rengi kullanılır. Kalibre edilmiş sahalarda takipçi, gözlemler arasında kat edilebilecek mesafeyi de denetler.
- Her takip kimliğinin takım rengi tüm kesitteki doğrudan gözlemlerden belirlenir. Serbest takipte kaybolan bir oyuncu yeni takip kimliği alabilir.
- Mini haritadaki numaralar konumlarında kalır, dar alanlarda üst üste gelebilir. Kamera piksel koordinatları ile saha koordinatları ayrı tutulur. Saha konumları için komşu kareler üzerinde medyan ve merkezli Gauss süzgeçleri kullanılır. Pencere boyu FPS ile ölçeklenir. Top için daha kısa bir pencere kullanılır. Kesintiler üzerinden yumuşatma yapılmaz. Harita, CSV, ısı haritası ve metre hesabı aynı düzeltilmiş saha koordinatlarını kullanır.
- Top adayları saha sınırı, şekil, boyut ve hareketle filtrelenir. Sarı işaret model tespitini, gri işaret ara tahmini gösterir. Oyuncu yakınlığı yalnızca tek ve yeterince yakın bir aday olduğunda sayılır. Topun görünmediği, tahmin edildiği veya birden fazla oyuncunun yakın olduğu süreler takım kontrolüne eklenmez.
- Tek kamerada havadaki topun zemine izdüşümü yaklaşık görünür. Isı haritasına yalnızca doğrudan gözlenen ayak konumları girer. Kamera geometrisi ve grup sınıflandırması elle etiketlenmiş bağımsız bir test setinde doğrulanmadı.
- Mevcut ağırlıklarla işlenen sekiz kısa kaydın 3.348 karesinden 443'ünde doğrudan top tespiti, 170'inde ara tahmin var. Bu değerler çıktı kapsamını gösterir. Doğruluk, recall ve mAP ölçmek için bağımsız insan etiketleri gerekir.
- Saha profili olmayan görüntülerde harita ve metre hesabı kapalıdır. Kamera hareketli olduğunda sabit profil kullanma. Kaynak ses izi dışa aktarılmaz.

### Test ve veri hazırlığı

```powershell
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe check_frame.py --input 23911040 --frame 360   # kodu kendi videonla değiştir
```

Testler model dosyası olmadan FPS korunumunu, sınıf sırasını, saha dönüşümünü, takip kayıplarını, takım rengi kararlılığını, konum süzgecini ve iptal işlemini sınar.

data_prep klasöründeki veri hazırlama betikleri ön etiket üretir. Top için hazırlık betiği iki kameradan Roboflow için ön etiketli 1280x1280 top parçaları keser. v3 ve v3b aynı görüntüleri kullanır. İlkinde sınıf 0 oyuncu, ikincisinde sınıf 0 toptur. Eğitimden önce etiketleri insan gözüyle kontrol et ve aynı maçtan kareleri tek bir bölmede tut. Hazırlık YAML dosyalarında train ile val aynı klasöre işaret edebildiği için doğrudan performans ölçümü yapma.
