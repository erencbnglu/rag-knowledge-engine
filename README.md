# RAG Knowledge Engine

RAG mimarisinin arama (retrieval) katmanı. Belgeleri vektörleştirir, sorulan soruya anlamca en yakın bölümleri kaynağıyla birlikte döndürür.

<p><picture>
  <source media="(max-width: 600px)" srcset="gorsel/rag-tel.png">
  <img src="gorsel/rag.png" width="100%" alt="İki soru ve anlamca en yakın bölümler: para iadesi ve kargo alımı. Sorularla başlıklar farklı kelimeler kullanır.">
</picture></p>

<sub>Sonuçlar, depodaki örnek belge üzerinde yapılan gerçek aramalardan alınmıştır. Değerler kosinüs uzaklığıdır; düşük değer daha yüksek benzerliği gösterir.</sub>

## Nasıl Çalışır

1. **Bölümleme:** Markdown belgeleri, anlam bütünlüğünü korumak için başlık yapısına göre bölünür.
2. **Vektörleştirme:** Her bölüm `gemini-embedding-001` modeliyle 3072 boyutlu bir vektöre dönüştürülür.
3. **Saklama:** Vektör, metin ve kaynak bilgisi PostgreSQL üzerinde pgvector ile birlikte tutulur.
4. **Arama:** Bölümler kosinüs uzaklığına göre veritabanında sıralanır, en yakın sonuçlar döner.
5. **Güncelleme:** Değişen belge yeniden işlendiğinde eski bölümleri kaldırılır, mükerrer kayıt oluşmaz.

## API

| Uç nokta | Görevi |
| :-- | :-- |
| `POST /search` | Soruya en yakın bölümleri getirir |
| `POST /documents` | Yeni içerik ekler |
| `GET /health` | Servis durumunu bildirir |

## Teknolojiler

`Python` `FastAPI` `PostgreSQL` `pgvector` `Gemini API` `Docker`
