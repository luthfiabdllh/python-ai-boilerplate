# Memecah modul menjadi service sendiri

Batas modul sengaja dibuat seperti batas service (lihat [ADR 0001](adr/0001-modular-monolith.md)), jadi memindahkan satu modul tidak memerlukan rewrite. Panduan ini memakai contoh `inference`, yang paling sering perlu di-scale terpisah karena boros CPU/GPU.

## Kapan perlu

- Modul butuh sumber daya atau skala yang berbeda, misalnya GPU, banyak replika, atau jadwal deploy sendiri.
- Modul dipegang tim lain dengan siklus rilis yang berbeda.
- Kalau hanya ingin image lebih kecil, pecah dulu lewat `MODULES` + `EXTRAS`. Satu codebase bisa dijalankan sebagai beberapa deployment dengan modul yang berbeda.

## Langkah

1. **Deploy kode yang sama dengan modul yang berbeda.** Ini cara termurah.
   - Deployment A: `MODULES=chat,rag,agents`, `EXTRAS=chat,rag,agents,observability`
   - Deployment B: `MODULES=inference`, `EXTRAS=inference,observability`

   Backend memanggil route `/v1/inference/*` ke deployment B.
2. **Ganti pemanggilan bus lintas modul dengan HTTP.** Modul lain hanya memakai kontrak di `app/shared/contracts/inference.py` (`DescribePredictors`, `RunPredictor`). Di deployment A, daftarkan handler pengganti untuk kontrak yang sama yang meneruskan panggilan ke deployment B lewat HTTP:

   ```python
   class RemoteRunPredictorHandler:
       def __init__(self, client: httpx.AsyncClient) -> None:
           self._client = client

       async def handle(self, command: RunPredictor) -> PredictorResult:
           response = await self._client.post(f"/v1/inference/{command.predictor}", json=command.input)
           data = response.json()["data"]
           return PredictorResult(data["predictor"], data["model"], data["version"], data["output"])
   ```

   Pemanggil (tool agent) tidak berubah, karena yang berganti hanya handler yang terdaftar di bus.
3. **Event.** `InProcessEventBus` hanya bekerja di dalam satu proses. Event yang harus menyeberang service membutuhkan broker (NATS, Kafka, Redis Streams) atau transactional outbox. Port `EventPublisher` sudah menjadi titik gantinya.
4. **Data.** Setiap modul punya schema PostgreSQL sendiri tanpa FK lintas schema, jadi schema-nya bisa dipindah ke database lain. Pindahkan juga migrasinya (`TARGET_METADATA` di `migrations/env.py`).
5. **Repo terpisah (opsional).** Salin `app/core`, `app/shared`, dan modulnya, lalu hapus modul lain dari `AVAILABLE_MODULES`. Aturan import-linter menjamin tidak ada import tersembunyi yang tertinggal.

## Yang tidak berubah

Kontrak HTTP, kode error, `X-Request-Id`, health check, dan metrik tetap sama, sehingga caller tidak perlu tahu bahwa modul sudah pindah service.
