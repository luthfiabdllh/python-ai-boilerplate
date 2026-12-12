# python-ai-boilerplate

Template layanan AI berbasis Python: **modular monolith** (hexagonal + CQRS per modul), pasangan dari `nest-boilerplate` dan `next-boilerplate`. Kontraknya sama dengan Nest: envelope `{ success, data, error, meta }`, kode error yang stabil, `X-Request-Id`, `/health/live|ready`, dan `X-Api-Key`.

> Status: **F1 Foundation**. Modul chat, RAG, inference (ONNX), dan agents menyusul di F2–F5. Dokumentasi lengkap ada di F6.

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
