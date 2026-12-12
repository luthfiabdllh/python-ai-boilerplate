# Architecture Decision Records (ADR)

Catatan keputusan arsitektur template ini: **apa** yang diputuskan, **kenapa**, dan **konsekuensinya**. Baca ini sebelum mengubah fondasi project.

| # | Keputusan | Status |
|---|---|---|
| [0001](0001-modular-monolith.md) | Modular monolith yang siap dipecah | Diterima |
| [0002](0002-hexagonal-cqrs.md) | Hexagonal + CQRS per modul | Diterima |
| [0003](0003-pydantic-ai.md) | Pydantic AI sebagai lapisan LLM, model dipilih lewat alias | Diterima |
| [0004](0004-stateless-dan-state-agent.md) | Layanan stateless; riwayat agent sebagai state bertanda tangan | Diterima |
| [0005](0005-rag-pgvector-hybrid.md) | RAG di PostgreSQL + pgvector dengan hybrid search | Diterima |
| [0006](0006-inference-onnx.md) | Inference ONNX lewat predictor bertipe dan manifest SHA-256 | Diterima |
| [0007](0007-kontrak-http.md) | Kontrak HTTP: envelope, kode error, SSE, X-Api-Key | Diterima |
| [0008](0008-runtime-dan-dependensi.md) | Runtime: Python 3.13 (uv), FastAPI, extras per modul | Diterima |
| [0009](0009-observability.md) | Observability: OpenTelemetry, Logfire, Prometheus, Sentry | Diterima |

## Menambah ADR baru

1. Salin [`0000-template.md`](0000-template.md) menjadi `NNNN-judul-singkat.md` dengan nomor berikutnya.
2. Isi konteks, keputusan, alternatif yang ditolak, dan konsekuensi.
3. Tambahkan baris baru di tabel di atas.
4. ADR tidak diedit setelah diterima. Kalau keputusan berubah, buat ADR baru dengan status "Menggantikan NNNN", lalu ubah status ADR lama menjadi "Digantikan oleh NNNN".
