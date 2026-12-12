# python-ai-boilerplate

Template layanan AI berbasis Python: **modular monolith** (hexagonal + CQRS per modul), pasangan dari `nest-boilerplate` dan `next-boilerplate`. Kontraknya sama dengan Nest: envelope `{ success, data, error, meta }`, kode error yang stabil, `X-Request-Id`, `/health/live|ready`, dan `X-Api-Key`.

> Status: **F5**: foundation + modul `chat`, `rag`, `inference`, `agents`. Ops dan dokumentasi lengkap menyusul di F6.

## Mulai cepat

```bash
brew install uv            # sekali saja
cp .env.example .env
make install               # .venv + dependensi (Python 3.13 diunduh otomatis oleh uv)
make dev                   # http://localhost:8000/docs
make check                 # lint + mypy + aturan arsitektur + test (= CI)
make db-up db-migrate      # Postgres (pgvector) lokal + migrasi, untuk modul rag
make test-int              # test integrasi dengan Postgres sungguhan
```

Dengan Docker: `docker compose up --build`. Urutannya postgres → migrate (`alembic upgrade head`) → app.

## Struktur

```
src/app/
├── main.py         app factory + composition root (memuat modul dari MODULES)
├── core/           config, logging, http (envelope, errors, request-id), security, health, sistem modul
├── shared/         kernel: domain (Entity, AggregateRoot, DomainEvent, DomainError), CQRS bus, EventBus, contracts
└── modules/        bounded context; tiap modul = module.py + domain/ application/ infrastructure/ presentation/
```

Aturan dependensi dicek oleh `make arch` (import-linter): `shared` tidak boleh import `core`/`modules`, `core` tidak boleh import `modules`, dan domain bebas framework.

## Modul `chat`

Aktifkan dengan `MODULES=chat`. Model dipilih lewat alias di `LLM_MODELS` (provider: `openai`, `openai-compatible` untuk Ollama/vLLM, `google`, `mock`). Default-nya `mock:echo`, jadi semua endpoint bisa dicoba tanpa API key.

| Endpoint | Fungsi |
|---|---|
| `POST /v1/chat` | Balasan untuk percakapan (`messages`, opsional `model`, `instructions`, `temperature`, `maxOutputTokens`) |
| `POST /v1/chat/stream` | Sama, sebagai SSE: `start` → `delta`* → `done` \| `error` |
| `GET /v1/chat/models` | Alias model yang boleh dipakai caller |
| `GET /v1/chat/tasks` | Daftar task structured output beserta JSON Schema-nya |
| `POST /v1/chat/tasks/{task}` | Menjalankan task (`summarize`, `classify`) dengan input dan output bertipe |

- System prompt ada di `src/app/modules/chat/prompts/system.md`. Ubah file ini untuk memberi persona sesuai proyek.
- Menambah task: buat `application/tasks/<nama>.py` dan `prompts/tasks/<nama>.md`, lalu daftarkan di `TASKS`. Route dan skema OpenAPI-nya terbentuk otomatis.
- Layanan ini stateless: riwayat percakapan disimpan oleh backend (Nest) dan dikirim di setiap request.

## Modul `rag`

Aktifkan dengan `MODULES=rag`. Modul ini butuh PostgreSQL + pgvector (`DATABASE_URL`) dan migrasi (`make db-migrate`). Embedding diatur lewat `RAG_EMBEDDING_MODEL` dan memakai API key `LLM_*` yang sama. Default-nya `mock:hash`, jadi bisa dicoba tanpa API key.

| Endpoint | Fungsi |
|---|---|
| `POST /v1/rag/documents` | Ingest teks/markdown. Bersifat upsert per `(namespace, externalId)`: konten yang sama dilewati, konten berbeda menggantikan chunk lama |
| `GET /v1/rag/documents?namespace=` | Daftar dokumen (dengan pagination) |
| `GET` / `DELETE /v1/rag/documents/{externalId}?namespace=` | Detail / hapus dokumen |
| `POST /v1/rag/search` | Hybrid search (vektor + full-text, digabung dengan RRF), dengan `filter` metadata |
| `POST /v1/rag/answer` | Jawaban dengan sitasi `[n]`. Kalau tidak ada sumber yang cukup relevan, kembali pesan "tidak ditemukan" tanpa memanggil LLM |
| `POST /v1/rag/answer/stream` | Sama, sebagai SSE: `start` (sources) → `delta`* → `done` \| `error` |

- Ingest massal dari folder: `uv run python -m app.cli rag-ingest ./docs --namespace kb`
- Chunking: dipotong per heading markdown, lalu dibagi per ±`RAG_CHUNK_SIZE` token dengan overlap.
- `RAG_EMBEDDING_DIMENSIONS` harus sama dengan kolom `vector(N)` hasil migrasi. App menolak start kalau berbeda.
- Modul lain bisa mencari lewat kontrak `SearchKnowledge` di QueryBus (`app/shared/contracts/rag.py`), tanpa import langsung.

## Modul `inference`

Aktifkan dengan `MODULES=inference`. Model ONNX dijalankan lewat *predictor* bertipe. Setiap predictor bersifat generik per jenis task dan membaca hal-hal spesifik model (urutan fitur, label, ukuran input, window, horizon) dari `metadata` di manifest. Melatih ulang model tidak memerlukan perubahan kode.

| Endpoint | Fungsi |
|---|---|
| `POST /v1/inference/tabular-classifier` | Klasifikasi dari fitur bernama (`rows`) |
| `POST /v1/inference/forecast` | Forecast multi-langkah dari `history` |
| `POST /v1/inference/image-classifier` | Upload gambar (multipart `file`) dengan opsi `?topK=` |
| `POST /v1/inference/object-detector` | Upload gambar, menghasilkan box, label, dan jumlah per label (format YOLO); opsi `?confidence=&iou=` |
| `GET /v1/inference/models`, `POST /v1/inference/models/reload` | Status model; memuat ulang dari manifest |
| `GET /v1/inference/predictors` | Daftar predictor beserta skema input dan output |

- Sumber model (`INFERENCE_MODEL_SOURCE`): `s3` (AWS S3, MinIO, R2, atau SeaweedFS di compose dengan `--profile s3`), `local` (folder), dan `mock` (tanpa file, default).
- Setiap file diverifikasi SHA-256 sebelum dimuat. Reload hanya mengganti model yang berubah; kalau versi baru gagal dimuat, versi lama tetap dipakai.
- Daftar predictor ada di `src/app/modules/inference/application/predictors/__init__.py`. Hapus contoh yang tidak dipakai, karena readiness menunggu semua predictor punya model.
- Model dibuat dengan skrip di `training/` (lihat `training/README.md`).

## Modul `agents`

Aktifkan dengan `MODULES=agents`. Agent didefinisikan di kode (`application/definitions.py`). Setiap agent punya instructions (`prompts/<nama>.md`), daftar tool, batas (jumlah request, tool call, dan token), dan alias model.

| Endpoint | Fungsi |
|---|---|
| `GET /v1/agents` | Daftar agent beserta tool-nya |
| `POST /v1/agents/{name}/run` | Satu giliran, atau melanjutkan run setelah approval |
| `POST /v1/agents/{name}/stream` | Sama, sebagai SSE: `start`, `delta`, `tool_call`, `tool_result`, lalu `done` \| `error` |

Alur percakapan (layanan tetap stateless):
1. `{"message": "...", "context": {"namespace": "acme"}}` mengembalikan `status` `completed` atau `awaiting_approval`, beserta `state`.
2. Simpan `state` apa adanya. Untuk giliran berikutnya kirim `{"state": "...", "message": "..."}`.
3. Kalau ada `pendingApprovals`, kirim `{"state": "...", "approvals": [{"toolCallId": "...", "approved": true}]}`.

- `state` berisi riwayat lengkap (pesan, tool call, dan hasil tool), dikompresi dan ditandatangani HMAC (`AGENTS_STATE_SECRET`, wajib di produksi). State yang diubah atau berasal dari agent lain akan ditolak.
- Tool bawaan:
  - `current_time`
  - `search_knowledge`: memakai modul rag lewat kontrak `SearchKnowledge`
  - `predictors`: satu tool per predictor JSON dari modul inference, lewat kontrak `RunPredictor`
  - `notify`: butuh approval, dan mempublikasikan event `NotificationRequested`
- Tool milik modul yang dimatikan tidak ditawarkan ke model.
- MCP: server remote (Streamable HTTP) didaftarkan di `AGENTS_MCP_SERVERS`, lalu agent memakainya lewat `tools=("mcp:<nama>",)`. Nama tool diberi prefix `<nama>_`, bisa disaring dengan `allowedTools`, dan butuh approval kecuali `requireApproval: false`.
- Argumen tool yang salah dikembalikan ke model sebagai pesan retry, sehingga model bisa memperbaikinya. Loop yang tidak berhenti dihentikan oleh batas dengan kode error `AGENT_LIMIT_EXCEEDED`.
