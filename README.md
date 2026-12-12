# python-ai-boilerplate

Template layanan AI berbasis Python: **modular monolith** (hexagonal + CQRS per modul), pasangan dari `nest-boilerplate` dan `next-boilerplate`. Kontraknya sama dengan Nest: envelope `{ success, data, error, meta }`, kode error yang stabil, `X-Request-Id`, `/health/live|ready`, dan `X-Api-Key`.

> Status: **F2**: foundation + modul `chat`. RAG, inference (ONNX), dan agents menyusul di F3–F5. Dokumentasi lengkap ada di F6.

## Mulai cepat

```bash
brew install uv            # sekali saja
cp .env.example .env
make install               # .venv + dependensi (Python 3.13 diunduh otomatis oleh uv)
make dev                   # http://localhost:8000/docs
make check                 # lint + mypy + aturan arsitektur + test (= CI)
```

Dengan Docker: `docker compose up --build`.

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
