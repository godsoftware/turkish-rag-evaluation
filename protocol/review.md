# Yanıt değerlendirme kılavuzu

Bu kılavuz yanıt üretiminden sonra uygulanır. Henüz insanlarca puanlanmış yanıt yok. Kısa yanıt anahtarını hazırlayan kişi bu işlemi bitirene kadar model çıktılarını açmamalıdır.

1. **Örneklem.** Sıralanmış 58 soru kimliğinden Python 3.12 ile `random.Random(20261217).sample(ids, 12)` kullan. Her sorunun dokuz koşulunu incele (108 kayıt). Benzer çıktılar bile farklı bağlamlara göre puanlanır. Yöntem ve boyut alanlarını gizle, satırları karıştır ve anonim anahtarı ayrı tut. Sonuca bakarak soru değiştirme.
2. **Doğruluk.** Her soru için kaynak makaledeki referans bölümünü okuyarak, yanıtları görmeden önce kısa ve kabul edilebilir Türkçe karşılıkları yaz. Sayılarda birimi ve belirsizlik ifadelerini koru. Bunları kaynak alıntısından ayrı kaydet. Yanıtın tamamı için doğru / kısmen doğru / yanlış / çekimser işaretle. Kaynak soruyu çözmüyorsa değerlendirilemez bayrağı ve gerekçe kullan. Doğruluk = tam doğru / değerlendirilebilir tüm yanıtlar. Çekimserler paydada kalır.
3. **Kanıt desteği.** Önce referansı gizle. Her olgusal iddia için ilk beş parçada destek var / yok / çelişki kodla ve parça numarası ile kısa gerekçe gir. Atıf başka parçayı gösteriyorsa atıf hatasını ayrı işaretle. Herhangi bir desteksiz ya da çelişkili iddia içeren yanıtı bir kez say. Payda en az bir olgusal iddia içeren yanıtlar. Payda sıfırsa oran tanımsızdır. Çekimserliği ayrıca tüm yanıtlar üzerinden ver. Kaynakla uyum ve referansa göre doğruluk ayrı eksenlerdir.
4. **Neden.** Referans ilk beşte yoksa beş parçada eşdeğer bilgi ara. Varsa alternatif kanıt, yoksa yanlış makale / yanlış bölüm / sınırda bölünme ayrımını yap. Referans var ama yanıt hatalıysa sayı, olumsuzluk, özne karışması veya gereksiz çekimserlik gibi gözlenebilir nedeni kaydet. Anlam belirsizse tahmin yürütme.
5. **Kalite denetimi.** Örneklemin en az 12 kaydını farklı sırada ikinci kez kodla. İkinci değerlendirici varsa bağımsız kodlamayı ve uyuşmayı bildir. Tek değerlendirici ile elde edilen tekrarı kişiler arası uyum olarak sunma. Sonuçları pay ve paydayla raporla. Bir koşulda 12 gözlem olduğu için yöntem sıralamasını kesinleştirme.

## Kayıt alanları

- Yanıt tablosu: blind_id, correctness, abstained, evidence_sufficient, error_type, notes
- İddia tablosu: blind_id, claim_id, text, support, supporting_passage_ids, cited_ids, citation_error, rationale
- Eşleştirme tablosu: blind_id, qid, size, method, run_id

Metinler ansiklopedik bir ölçme kümesidir. Değerlendirme, tıbbi doğrulama veya kişisel sağlık tavsiyesi amacı taşımaz.
