# RoadScan: şu ana kadar yapılanlar

Son güncelleme: 30 Kasım 2026. Ayrıntılar `README.md` ve `docs/` altında.

## Kısa özet

- Kaggle'daki RDD2022 kopyasının hazır bölmesinde train, val ve test arasında aynı sahneler vardı. Veri setini sızıntısız olacak şekilde yeniden böldük ve bölmeyi ayrı bir scriptle doğruladık.
- YOLOv8n ile üç eğitim yaptık:
  - B0: augmentation kapalı.
  - A5: Ultralytics'in varsayılan augmentation ayarları.
  - A5_960: A5'in 960 px çözünürlükte eğitilmiş hali.
- Varsayılan augmentation, val kümesinde mAP50-95'i 0.174'ten 0.259'a çıkardı (+8.5 puan). Öneride hedeflediğimiz +2 puan val'da aşıldı, ama başarı ölçütü test kümesinde değerlendirilecek ve test henüz çalıştırılmadı.
- Sıradaki iş kapasite karşılaştırması (YOLOv8s ve YOLO11n). Ardından test kümesinde tek bir değerlendirme ve prototip gelecek.

## 1. Veri seti

Kaynak Kaggle'daki `aliabdelmenam/rdd-2022`: 7 kaynaktan 38.385 görüntü (Japonya, Hindistan, Norveç, ABD, Çekya, Çin drone ve Çin motosiklet).

Görüntüleri algısal hash (pHash) ile karşılaştırınca hazır bölmede, farklı bölmelere düşmüş 2.485 aynı sahne çifti çıktı. Bunların bir kısmı yalnızca farklı sıkıştırılmış, birebir aynı karelerdi. Böyle bir bölmede model test görüntüsünün neredeyse aynısını eğitimde görür ve test skoru gerçekte olduğundan yüksek çıkar.

Bu yüzden şunları yaptık:

- Aynı kaynaktan gelen ve pHash mesafesi kaynağa özgü eşiğin (8 ile 12 arası) altında kalan görüntüleri aynı gruba koyduk. Her grup bütün olarak tek bir bölmeye gitti.
- Bölme oranı 70/15/15. Her kaynak ve her sınıf bu oranda dağıldı. Sonuç 26.818 train, 5.746 val ve 5.748 test görüntüsü.
- "Other corruption" sınıfı (rögar kapağı, şerit çizgisi, yaya geçidi, yama) dört hasar sınıfımızdan biri değil. Etiketlerini çıkardık ama görüntüleri arka plan olarak tuttuk. Pothole sınıfı D40 oldu (id 3).
- 73 birebir kopyayı attık.
- Her bölmedeki görüntülerin yaklaşık %38'inde hasar yok. Bu görüntüler yanlış alarm oranını ölçmek için kullanılıyor.

`verify_dataset.py`, bölmeyi oluşturan scriptten ayrı yazıldı ve her şeyi diskten yeniden hesaplıyor. Dokuz kontrolün hepsi geçti (`data/processed/rdd4_v1/verification_report.md`).

## 2. Değerlendirme yöntemi

- mAP50 ve mAP50-95 Ultralytics `model.val`'dan geliyor. Precision, recall, F1 ve yanlış alarm oranı ise IoU 0.5'te birebir eşleştirme yapan kendi kodumuzdan geliyor. İki kaynağın sayıları birbirine karıştırılmıyor.
- Güven eşiği val'da F1'i en yüksek yapan değer olarak seçiliyor. Test bu eşiği aynen kullanmak zorunda; script testte yeni eşik seçilmesine izin vermiyor.
- Test kümesi en sonda, baseline ve seçilen model için birer kez çalıştırılacak. Model seçimi, eşik seçimi ve hata incelemesinin hepsi val'da yapılıyor.
- Görüntüye kare dolgu (letterbox) eklendiğinde mAP, minimum dolguya göre yaklaşık 1.5 puan değişiyor. Augmentation'sız model bu farktan daha çok etkileniyor. Bu yüzden tüm ölçümleri prototipin kullanacağı minimum dolguyla yapıyoruz.

## 3. Deneyler ve sonuçlar (val)

Ortak ayarlar: COCO ön eğitimli model, imgsz 640, batch 16, 100 epoch, SGD, seed 0. Her run'da val mAP50-95'i en yüksek olan checkpoint kullanılıyor.

| Run | Ayar | mAP50 | mAP50-95 | D40 AP50-95 | F1 | Yanlış alarm |
|---|---|---|---|---|---|---|
| B0 | Augmentation kapalı | 0.388 | 0.174 | 0.108 | 0.459 | %10.1 |
| A5 | Varsayılan augmentation | 0.512 | 0.259 | 0.182 | 0.527 | %7.0 |
| A5_960 | A5, 960 px | 0.529 | 0.263 | 0.193 | 0.541 | %7.2 |

- B0 en iyi sonucuna 15. epoch'ta ulaştı, sonra ezberlemeye başladı (100. epoch'ta 0.121). A5 100. epoch'ta hâlâ yükseliyordu.
- 960 px genel skoru yalnızca 0.4 puan artırdı. Tek seed ile bu fark gürültü sınırında kalıyor.
- 960 px'in kazancı büyük Norveç karelerinde toplandı: Norveç'te mAP50-95 0.102'den 0.136'ya çıktı. Diğer kaynaklardaki görüntüler zaten 512 ile 720 px arasında olduğu için onlarda bir değişiklik olmadı.
- Üç model de RTX 4070 Super'da tek görüntüyü yaklaşık 5.5 ms'de işliyor.

## 4. Sonuçları ne sınırlıyor

Val tahminlerini hata türlerine ayırdık ve hatalı örneklere tek tek baktık.

- Her sınıfta mAP50-95, mAP50'nin yaklaşık yarısı. Yani model hasarı buluyor ama kutuyu etiketle tam örtüştüremiyor. Görsel incelemede bunun büyük kısmının etiketleme kuralından geldiği görülüyor. Uzun bir çatlak bazen tek kutuyla, bazen parça parça işaretlenmiş; çukurun kenarı bazen kutuya dahil edilmiş, bazen edilmemiş.
- Sınıf karışması küçük bir sorun. Sınıf hatalarının hepsi düzeltilse mAP50-95 yalnızca 1.4 puan artıyor.
- Norveç'in 4040x2035 kareleri 640 px'e inince hasarlar birkaç piksele düşüyor. Bu kaynakta mAP50-95 0.10, D40 recall %6.5.
- D40 (çukur) tarafında model çukurları görüyor ama emin olamıyor. Val'daki çukurların %81'i çok düşük eşikte bulunuyor, ama kullandığımız eşikte bunun yalnızca %34'ü kalıyor. Yanlış alarmların yarısından fazlası rögar kapağı ve yama gibi arka plan nesneleri.
- Etiket gürültüsü de bir sınır koyuyor. İncelediğimiz kaçırılan çukurların yaklaşık dörtte birinde görüntüde çukur seçilemiyor. En yüksek güvenli yanlış alarmların yaklaşık dörtte biri ise etiketlenmemiş gerçek çukur.
- D40'a val'da kendi eşiği verildiğinde F1 0.431'den 0.450'ye, recall 0.34'ten 0.41'e çıkıyor. Bu, yeniden eğitim gerektirmeyen bir iyileştirme ve prototipte kullanılabilir.

## 5. Öneriden sapmalar ve karşılaştırma notları

Raporda açıklanacak sapmalar:

- Hazır bölme yerine sızıntısız yeniden bölme kullandık.
- "Other corruption" etiketlerini çıkardık.
- Augmentation ailelerini tek tek denemeyi (A1 ile A4 arası) hesaplama bütçesi nedeniyle bıraktık. Yerine varsayılan augmentation paketi, bir çözünürlük denemesi ve kapasite karşılaştırması geldi. Raporda augmentation etkisi "B0'a karşı varsayılan paket" olarak sunulacak; hangi alt ayarın ne kadar katkı yaptığını iddia etmeyeceğiz.
- Eğitimler Colab yerine yerel GPU'da yapıldı.

Karşılaştırma yaparken dikkat edilmesi gerekenler:

- Önceki ilerleme raporundaki sonuçlar farklı ve daha küçük bir veri setiyle (Roboflow, 4.913 görüntü) alındı. Bu sayılarla doğrudan karşılaştırılamaz.
- Kaggle'da gördüğümüz YOLOv8m notebook'unun 0.355 mAP50-95 sonucu üç açıdan farklı bir koşulda alınmış: sızdıran hazır bölme, beş sınıfın ortalaması ve bizimkinden 8 kat büyük bir model. Dört hasar sınıfı üzerinden hesaplanınca 0.315'e düşüyor.

## 6. Sıradaki adımlar

1. YOLOv8s ve YOLO11n'i A5 ayarlarıyla 640 px'te eğitmek. Scriptler hazır; bir run 3 ile 6 saat sürüyor.
2. Final modeli val'da seçmek. Kural testten önce yazıldı: modeller mAP50-95'e göre sıralanacak, 1 puandan küçük farklar beraberlik sayılacak ve beraberlikte daha ucuz model seçilecek.
3. Baseline ile seçilen modeli test kümesinde birer kez değerlendirmek.
4. Prototip (öneri formuna göre Sena). Görüntü yükleme ve tespitlerin gösterilmesi. Ön işleme, değerlendirmede kullandığımız Ultralytics varsayılan tek görüntü `predict` çağrısıyla aynı olmalı. Seçilen modelin ağırlığı repoda yok (boyut nedeniyle); ayrıca paylaşılacak.
5. Hata analizi ve model karşılaştırması (Elif). `reports/eval/*/val/` altında sınıf, kaynak ve eşik bazında dosyalar hazır. Analiz test kümesine bakılmadan val üzerinde yapılmalı.
6. Raporun veri bölümü (Barış). Kararlar ve eşikler `docs/data.md` dosyasında, doğrulama sonucu `verification_report.md` dosyasında.

## Repoda nereye bakmalı

| Ne | Nerede |
|---|---|
| Kurulum ve komutlar | `README.md` |
| Veri kararları | `docs/data.md`, `docs/figures/` |
| Değerlendirme yöntemi | `docs/evaluation.md` |
| Hız ölçüm yöntemi | `docs/speed.md` |
| Split tanımı (her görüntünün bölmesi) | `data/processed/rdd4_v1/manifest.csv` |
| Eğitim ayarları ve epoch bazında metrikler | `runs/<run>/args.yaml`, `runs/<run>/results.csv` |
| Val sonuçları | `reports/eval/<run>/val/summary.md` |
| Hız sonuçları | `reports/speed/<run>_fp32/summary.md` |
