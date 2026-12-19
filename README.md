# PitchVision · Halı saha analizi

Tek kameradan çekilmiş bir videoda oyuncuları ve topu izler. Sabit kamera için saha sınırını tanımladığında oyuncuların ayak noktalarını 2D haritaya taşır. Çıktıda maç videosu, ısı haritası, takip tablosu ve top kayıtları birlikte yer alır.

## Windows'ta çalıştırma

**Hazır videoyu izlemek için** Windows Dosya Gezgini ile masaüstündeki AIproje klasörüne gir ve **IZLE.html** dosyasına çift tıkla. Video ve raporlar için terminal açman gerekmez.

Bu bilgisayarda sanal ortam, model ve videolar hazır. **Baslat.cmd** dosyasına çift tıkla. Terminal açık kaldığı sürece yerel kontrol paneli çalışır. Tarayıcı açılmazsa terminalde görünen adresi kullan. İşin bitince terminalde Ctrl+C ile kapat.

1. Listeden 23911040 kodlu Saha 2 klibini, PitchVision V4 modelini, 1280 giriş boyutunu ve **7'ye 7 · Kaleciler 1** seçeneğini kullan.
2. Önizlemedeki yeşil saha sınırını kontrol et. Uzun kayıtlarda önce ilk 5 saniyeyi dene.
3. **Analizi başlat** düğmesine bas. İşlem bitince **Son raporu aç** veya **Videoyu izle** bağlantısına tıkla. Aynı sekmede açılır. Paneli açık tut ve geri dönmek için tarayıcının geri düğmesini kullan.
4. Rapor tablosunda takip numarasını seç. Video o numaranın ilk göründüğü ana gider. Aynı oyuncunun gözlenen konumları ısı haritasında gösterilir.

**Tespit modeli** listesinden `models/best.pt` veya `models/PitchVision_V4.pt` dosyasını seçebilirsin. Listede yalnızca kurulu modeller görünür. V4 seçildiğinde model girişi 1280 olur. İki modeli karşılaştırırken aynı videoyu, süreyi ve çözünürlüğü seç. Topun işaretlendiği kare sayısı tek başına doğruluğu göstermez.

Hazır raporlar için output_videos/raporlar.html dosyasını doğrudan açabilirsin. Yeni analizler için panelde **Maç raporları** düğmesi listeyi yeniler. Panel yalnızca bu bilgisayarda çalışır. Videolar bir dış servise yüklenmez.

## Yeni bilgisayarda kurulum

Python 3.11 ve üstü gerekir. Windows üzerinde Python 3.13 ile test edildi.

```powershell
git clone https://github.com/efeiregur/hali-saha-analiz.git
Set-Location hali-saha-analiz
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Model, veri setleri, maç videoları ve analiz çıktıları Git kapsamı dışında. Projedeki özel YOLO ağırlıklarını models/best.pt yoluna, videoları input_videos klasörüne koy. Modelin sınıfları player ve ball olarak adlandırılmalı. Sınıf sırası değişebilir. Eski modeldeki goalkeeper oyuncuya dahil edilir, referee ayrı tutulur ve takibe katılmaz.

## Komut satırı

Proje kökünde PowerShell ile çalıştır. Varsayılan komut önce 23911040 kodunu arar. Bulamazsa klasördeki en küçük MP4 dosyasını seçer.

```powershell
.\.venv\Scripts\python.exe main.py --list
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe main.py -i 23911040 --start 9 --seconds 6 --imgsz 960
.\.venv\Scripts\python.exe main.py -i mac1 --seconds 5 --no-map
.\.venv\Scripts\python.exe main.py -i mac2 --seconds 5 --bib green
.\.venv\Scripts\python.exe catalog.py
```

- `--input` dosya yolu veya video kodu kabul eder. `--output` yeni bir klasör belirtir. Önceki analizler korunur.
- `--bib` için yellow, orange, green, red, blue ve none seçenekleri var. Özel olarak girilmezse kamera profilindeki değer kullanılır.
- `--device cpu` işlemciyi, `--device 0` uygun CUDA kurulumu varsa ilk ekran kartını kullanır.
- `--pitch-m EN BOY` saha genişliği ve uzunluğunu metre cinsinden alır. Hız ve mesafe yalnızca kalibre edilmiş sahada ve iki ölçü verildiğinde üretilir. Sonuçlar yaklaşık değerlerdir.
- `--model` farklı ağırlık dosyası seçer. Özel model dosyalarını güvendiğin bir kaynaktan al.

## Kamera kalibrasyonu

calibrations.json dosyasında sekiz kısa klip ve mac2 için yaklaşık profiller bulunur. Profil seçimi dosya adının sonundaki koda bağlıdır. Sabit görüntüde değişen kamera açısı, kırpma veya yakınlaştırma, eski profili geçersiz kılar. mac1 hareketli yayın olduğu için varsayılan harita kapalıdır. Kamera hareketi otomatik algılanmaz.

Yeni bir sabit kamerada panelden **Sahayı elle işaretle** seçeneğini kullan. Köşelerin hepsinin görünmesi gerekmez.

1. Sahanın görünen sınırına sırayla istediğin kadar nokta koy. Saha kadrajdan taşıyorsa görüntünün kenarına da nokta koy. Sonra **Sınır tamam** düğmesine bas.
2. Videoda bilinen bir saha noktasına tıkla, ardından küçük sahada bu noktanın karşılığını seç. Seçilebilecek noktalar dört köşe, orta çizginin iki ucu, orta nokta ve iki kalenin ortası. Üst kale, videoda uzakta kalan kaledir.
3. Üçü aynı çizgide olmayan en az 4 nokta gerekir. 5 veya daha fazla nokta seçilirse lens bükülmesi, 6 veya daha fazla noktada lens merkezi de otomatik hesaplanır. Önizlemedeki beyaz kesikli çizgiler hesaplanan sahayı gösterir. Videodaki çizgilerle örtüşmüyorsa **Geri al** ile yanlış noktayı kaldır.
4. **Bu kamera için kaydet** işaretliyse profil, video kodunun altında calibrations.json dosyasına yazılır. Aynı kodlu video sonraki analizlerde bu profili otomatik kullanır.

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

- İlk geçişte YOLO her kareyi bir kez işler. Takipçi yaklaşık 0,24 saniyelik bir pencereyle kısa kayıpları doldurur. Geçici dosyaya kutular ve top konumları yazılır. İkinci geçişte özgün kareler tekrar okunur ve sonuçlar çizilir. Tüm video belleğe alınmaz. Çizim tamamlandığında ya da işlem iptal edildiğinde geçici kayıt silinir.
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
.\.venv\Scripts\python.exe yolo_inference.py --input 23911040 --frame 360
```

Testler model dosyası olmadan FPS korunumunu, sınıf sırasını, saha dönüşümünü, takip kayıplarını, takım rengi kararlılığını, konum süzgecini ve iptal işlemini sınar. Örnek gösterim için 23911040 kodlu klibin 11–13. saniyelerine bak.

scripts klasöründeki veri hazırlama betikleri ön etiket üretir. v3 ve v3b aynı görüntüleri kullanır. İlkinde sınıf 0 oyuncu, ikincisinde sınıf 0 toptur. Eğitimden önce etiketleri insan gözüyle kontrol et ve aynı maçtan kareleri tek bir bölmede tut. Hazırlık YAML dosyalarında train ile val aynı klasöre işaret edebildiği için doğrudan performans ölçümü yapma.

### Proje geçmişi

Başlangıç kodu [abdullahtarek/football_analysis](https://github.com/abdullahtarek/football_analysis) projesinden uyarlandı. Taktik görünüm için [hasan-bakr/Soccer_Analyzer](https://github.com/hasan-bakr/Soccer_Analyzer) incelendi. Buradaki uygulama tek kamera ve 2D saha projeksiyonu kullanır. Çift kamera, 3D top yüksekliği, otomatik gol veya ofsayt kararı içermez.
