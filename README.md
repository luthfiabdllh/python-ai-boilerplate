# python-ai-boilerplate

Template layanan AI berbasis Python, dirancang sebagai pasangan [`nest-boilerplate`](../nest-boilerplate) (backend) dan [`next-boilerplate`](../next-boilerplate) (frontend). Bentuknya **modular monolith** (hexagonal + CQRS per modul) dengan empat modul yang bisa dinyalakan dan dimatikan:

| Modul | Isi |
|---|---|
| `chat` | Percakapan (JSON dan SSE), plus task structured output bertipe (`summarize`, `classify`) |
| `rag` | Ingest teks/markdown ke PostgreSQL + pgvector, hybrid search, jawaban dengan sitasi dan guardrail "tidak ditemukan" |
| `inference` | Model ONNX lewat predictor bertipe: tabular, forecast, klasifikasi gambar, deteksi objek (YOLO) |
| `agents` | Agent dengan tool calling (memakai RAG dan inference lewat kontrak), approval manusia, dan MCP |

Kontraknya sama dengan Nest: envelope `{ success, data, error, meta }`, kode error yang stabil, `X-Request-Id`, `/health/live|ready`, dan `X-Api-Key`. Semua provider punya versi mock, jadi template ini bisa langsung dijalankan tanpa API key.

## Mulai cepat

```bash
brew install uv                # sekali saja
cp .env.example .env
make install                   # Python 3.13 (uv) + semua extras + git hooks
make dev                       # http://localhost:8000/docs
make check                     # = CI: lint, format, mypy, aturan arsitektur, test
```

Modul `rag` membutuhkan PostgreSQL:

```bash
make db-up db-migrate          # Postgres + pgvector lokal (compose) dan migrasi
make test-int                  # test integrasi dengan Postgres sungguhan
```

Dengan Docker: `docker compose up --build`. Urutannya postgres → migrate → app, dan keempat modul aktif dengan model mock.

## Perintah

| Perintah | Fungsi |
|---|---|
| `make dev` | API dengan hot reload |
| `make check` | Definition of done (sama dengan CI, tanpa Docker) |
| `make test-int` | Test integrasi dengan PostgreSQL + pgvector |
| `make new-module name=billing` | Membuat kerangka modul baru yang langsung terhubung |
| `make db-migrate` / `make db-revision m="…"` / `make db-check` | Menerapkan migrasi / membuat migrasi dari ORM / mengecek drift |
| `make evals` / `make evals-smoke` | Evals kualitas dengan model dari `.env` / dengan mock |
| `make openapi` | Memperbarui `openapi.json` (di-commit; CI menolak snapshot yang basi) |
| `make docker` | Build image produksi |

## Struktur

```
src/app/
├── main.py           app factory + composition root (memuat modul dari MODULES)
├── cli.py            python -m app.cli rag-ingest ./docs --namespace kb
├── core/             config, logging, http, security, health, sistem modul, database, llm, metrics, telemetry
├── shared/           kernel: domain, kode error, CQRS bus, EventBus, pagination, contracts antar-modul
└── modules/<modul>/  module.py + settings.py + domain/ application/ infrastructure/ presentation/
migrations/           Alembic (satu schema PostgreSQL per modul)
training/             skrip offline yang menghasilkan model ONNX + manifest
evals/                pydantic-evals: kualitas task chat dan jawaban RAG
docs/adr/             catatan keputusan arsitektur
```

Aturan dependensi (`make arch`, import-linter):
- Modul tidak boleh saling import.
- Domain bebas dari framework.
- Lapisan application tidak boleh meng-import SDK atau framework web.
- `shared` tidak boleh meng-import `core` maupun modul.

## Konfigurasi

Semua variabel ada di [`.env.example`](.env.example), beserta penjelasannya. Variabel yang dibiarkan kosong berarti memakai nilai default. Variabel utama:

| Variabel | Fungsi |
|---|---|
| `MODULES` | Daftar modul yang aktif, mis. `chat,rag` |
| `API_KEYS` | Kunci yang diterima di header `X-Api-Key` (wajib di produksi) |
| `LLM_MODELS` | Daftar alias model: `default=openai:gpt-5.2,fast=google:gemini-3-flash,local=openai-compatible:llama3.3` |
| `DATABASE_URL` | PostgreSQL untuk modul `rag` |
| `RAG_EMBEDDING_MODEL` | Model embedding, mis. `openai:text-embedding-3-small` |
| `INFERENCE_MODEL_SOURCE` | Sumber model: `s3`, `local`, atau `mock` |
| `AGENTS_STATE_SECRET` | Kunci HMAC untuk `state` agent (wajib di produksi) |

Di produksi (`APP_ENV=production`), app menolak start kalau masih memakai provider mock, `API_KEYS` kosong, atau secret default.

## Modul `chat`

| Endpoint | Fungsi |
|---|---|
| `POST /v1/chat` | Balasan untuk percakapan (`messages`, opsional `model`, `instructions`, `temperature`, `maxOutputTokens`) |
| `POST /v1/chat/stream` | Sama, sebagai SSE: `start` → `delta`* → `done` \| `error` |
| `GET /v1/chat/models` | Alias model yang boleh dipakai caller |
| `GET /v1/chat/tasks`, `POST /v1/chat/tasks/{task}` | Daftar task structured output dan cara menjalankannya |

- System prompt ada di `src/app/modules/chat/prompts/system.md`.
- Menambah task: buat `application/tasks/<nama>.py` dan `prompts/tasks/<nama>.md`, lalu daftarkan di `TASKS`.

## Modul `rag`

| Endpoint | Fungsi |
|---|---|
| `POST /v1/rag/documents` | Ingest teks/markdown. Upsert per `(namespace, externalId)`; konten yang sama dilewati |
| `GET /v1/rag/documents`, `GET`/`DELETE …/{externalId}` | Daftar dokumen (dengan pagination), detail, hapus |
| `POST /v1/rag/search` | Hybrid search (vektor + full-text, RRF) dengan `filter` metadata |
| `POST /v1/rag/answer`, `/answer/stream` | Jawaban dengan sitasi `[n]`; tanpa sumber yang relevan, kembali pesan "tidak ditemukan" tanpa memanggil LLM |

- Ingest massal: `uv run python -m app.cli rag-ingest ./docs --namespace kb`.
- `RAG_EMBEDDING_DIMENSIONS` harus sama dengan kolom `vector(N)` hasil migrasi.

## Modul `inference`

| Endpoint | Fungsi |
|---|---|
| `POST /v1/inference/tabular-classifier` | Klasifikasi dari fitur bernama |
| `POST /v1/inference/forecast` | Forecast multi-langkah dari window histori |
| `POST /v1/inference/image-classifier` | Upload gambar (multipart `file`), opsi `?topK=` |
| `POST /v1/inference/object-detector` | Box, label, dan jumlah per label (YOLO), opsi `?confidence=&iou=` |
| `GET /v1/inference/models`, `POST …/models/reload`, `GET …/predictors` | Status model, reload dari manifest, dan skema I/O |

- Model dibuat oleh skrip di [`training/`](training/README.md) dan diverifikasi SHA-256 sebelum dimuat.
- Reload hanya mengganti model yang berubah; kalau versi baru gagal dimuat, versi lama tetap dipakai.
- Hapus predictor contoh yang tidak dipakai, karena readiness menunggu semua predictor punya model.

## Modul `agents`

| Endpoint | Fungsi |
|---|---|
| `GET /v1/agents` | Daftar agent beserta tool-nya |
| `POST /v1/agents/{name}/run`, `/stream` | Satu giliran, atau melanjutkan run setelah approval |

1. `{"message": "...", "context": {"namespace": "acme"}}` mengembalikan `completed` atau `awaiting_approval`, beserta `state`.
2. Giliran berikutnya: `{"state": "...", "message": "..."}`.
3. Approval: `{"state": "...", "approvals": [{"toolCallId": "...", "approved": true}]}`.

Tool bawaan:
- `current_time`
- `search_knowledge`: memakai modul rag
- `predict_*`: memakai modul inference
- `notify`: butuh approval
- MCP: server remote lewat `AGENTS_MCP_SERVERS`

## Observability

Pasang extra `observability` (sudah termasuk di `all`). Setiap bagian baru aktif kalau dikonfigurasi:

| Variabel | Efek |
|---|---|
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Trace OpenTelemetry (FastAPI, httpx, SQLAlchemy, Pydantic AI) ke collector OTLP |
| `LOGFIRE_TOKEN` | Trace ke Pydantic Logfire |
| `METRICS_PORT` | Prometheus `/metrics` (default 9464; jangan diekspos ke publik) |
| `SENTRY_DSN` | Error tak terduga dikirim ke Sentry |

Setiap baris log membawa `request_id`, serta `trace_id` dan `span_id` kalau tracing aktif.

## Docker dan rilis

- `docker build --build-arg EXTRAS=chat,rag,observability .` menghasilkan image yang hanya berisi modul yang dipakai. Defaultnya `all`.
- Migrasi dijalankan dari image yang sama: `docker run --rm -e DATABASE_URL=… <image> alembic upgrade head`.
- Rilis memakai release-please (`.github/workflows/release.yml`): merge PR rilis → tag `vX.Y.Z` → `CHANGELOG.md` → image `ghcr.io/<owner>/<repo>:X.Y.Z`.
- Commit wajib mengikuti Conventional Commits (dicek oleh hook `commit-msg`).
- Evals dengan model sungguhan bisa dijalankan manual dari tab Actions (`Evals`).

## Dokumentasi lanjutan

- [docs/adr/](docs/adr/README.md): keputusan arsitektur dan alasannya
- [docs/extraction.md](docs/extraction.md): memindahkan sebuah modul menjadi service sendiri
- [training/README.md](training/README.md): melatih dan mempublikasikan model ONNX
- [CLAUDE.md](CLAUDE.md): konvensi untuk Claude Code dan kontributor
