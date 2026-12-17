# Yanıt üretimi ve doğrulama

## Deneyin sınırları

Birincil araştırma tasarımındaki 58 soru, üç erişim yöntemi ve üç parça sınırı korunur. Her istemde beş parça vardır. Ek bütçe analizlerindeki değişken sayıda parçalar bu aşamada yer almaz. Yöntem ve soru kimlikleri yalnızca eşleştirme için saklanır. Modelin gördüğü metin protocol/prompt.txt şablonundaki soru ve sıralı beş metin parçasından ibarettir. Makale kimliği, referans alıntısı ve başarı etiketleri modele verilmez.

İki ayrı ayar aynı beş metni aynı sırada getirebilir. q048 için BM25 ve RRF 512 koşullarında bu gerçekleşti. Bu nedenle 522 kayıt ve 521 farklı istem vardır. İki koşulu ayrı istekler olarak çalıştırıyoruz.

## Model ve çalıştırma

Yerel model [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), 4 bit [Unsloth Q4_K_M GGUF](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/tree/a06e946bb6b655725eafa393f4a9745d460374c9) ve [llama.cpp b13413](https://github.com/ggml-org/llama.cpp/releases/tag/b13413) ile çalışır. Bu adım, erişimde kullanılan CPU tabanlı PyTorch ortamını değiştirmez. CUDA kitaplıkları ve yürütülebilir dosyalar proje dizinindeki runtime klasöründedir. İstekler yalnızca yerel makineye gönderilir. Çalışma tamamlanınca sunucu kapanır.

- Model sürümü ve SHA-256 özetleri `turkish_rag/generation/setup.py` içinde sabittir. İstem özetleri, sohbet biçimi, cihaz ve üretim ayarları results/generation/manifest.json dosyasına yazılır.
- Üretim açgözlüdür. Her adımda en yüksek olasılıklı token seçilir. Sıcaklık 0, top_k 1, tohum 20261217 ve en fazla 128 yeni token kullanılır. GPU ve sayısal kitaplıklar değişirse küçük farklılıklar mümkündür.
- Bağlam sınaması her istemi modelin tokenizer'ından geçirir. En uzun girdinin token sayısı kadar sentetik bir istem ve iki deney dışı Türkçe soru pilotu oluşturur. Bu kayıtlar pilot.json içinde saklanır ve 522 yanıta dahil edilmez.
- Soru ve boyut gruplarının sırası sabit tohumla karıştırılır. Süreler istek gönderiminden yanıtın dönmesine kadar geçen süredir. Eşzamanlılık, önbellek ve ısınma etkileri nedeniyle tek istek hız kıyaslaması olarak kullanılmamalıdır.
- records klasöründe her başarılı istek için tek bir JSON tutulur. Kısmi dosyalar tamamlanmış kabul edilmez. Aynı çalışma kimliği ve aynı istem özeti varsa mevcut kayıt korunur. Model ve protokol farklıysa aynı klasörde birleştirme durur.

## Tekrar üretme

Mevcut kayıtları doğrulamak için model indirmeye gerek yoktur. Windows PowerShell içinde proje kökünde aşağıdaki komutları çalıştırın. Çıktıları incelemeden önce bağımsız kısa referanslar hazırlanmalıdır.

```powershell
.\.venv\Scripts\python.exe -m turkish_rag.generation.audit
.\.venv\Scripts\python.exe -m turkish_rag.generation.view
.\.venv\Scripts\python.exe -m unittest -v
```

Yeni çalıştırma için önce proje kökünde `python -m turkish_rag` ile erişim deneyini tamamlayın. Sıfırdan model ve araç indirmeleri için yaklaşık 3,2 GB ağ trafiği ve ek yerel disk alanı gerekir. CUDA 13.5 ile uyumlu NVIDIA sürücüsü bulunan Windows x64 bilgisayar hedeflenmiştir. Depoda yalnızca üretimin özet tablosu bulunur. Yeni bir denetim bu tabloyu günceller.

```powershell
.\.venv\Scripts\python.exe -m turkish_rag.generation.setup
.\.venv\Scripts\python.exe -m turkish_rag.generation.generate --pilot-only
.\.venv\Scripts\python.exe -m turkish_rag.generation.generate
.\.venv\Scripts\python.exe -m turkish_rag.generation.audit
.\.venv\Scripts\python.exe -m turkish_rag.generation.view
```

Yarım kalan üretimi sürdürmek için yalnızca `python -m turkish_rag.generation.generate` komutunu tekrarlayın. Birleştirilmiş answers.jsonl ve run_summary.csv dosyaları doğrulama komutuyla yeniden oluşturulur.

## Sonuçların yorumu

**literal_abstentions** baştaki ve sondaki boşluklar atıldıktan sonra “Yeterli kanıt yok.” ifadesiyle birebir eşleşen satırları sayar. Başka kelimelerle ifade edilen çekimserlikleri kaçırabilir. **with_marker** [1] ile [5] arasında en az bir tekil işaret içeren yanıt sayısıdır. Bir işaretin varlığı iddianın desteklendiğini göstermez. **limit_stops** üretim bütçesini dolduran yanıtları gösterir. Tamlık denetimi, modelin yanıtlarının doğru olduğunu veya halüsinasyon içermediğini kanıtlamaz. Üretilen metinler tıbbi tavsiye amacıyla kullanılmamalıdır.
