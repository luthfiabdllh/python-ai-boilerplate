# 0009. Observability: OpenTelemetry, Logfire opsional, Prometheus, Sentry

- **Status:** Diterima
- **Tanggal:** 2026-12-12

## Konteks

Biaya dan kualitas layanan AI ditentukan oleh hal yang tidak terlihat di log biasa: token per model, tool yang dipanggil agent, latensi provider, dan durasi inferensi. Project yang memakai template ini juga memakai backend observability yang berbeda-beda.

## Keputusan

Semua komponen ada di extra `observability`, dan masing-masing baru aktif kalau dikonfigurasi:

- **Tracing dengan OpenTelemetry SDK** ke collector OTLP/HTTP (`OTEL_EXPORTER_OTLP_ENDPOINT`). Yang diinstrumentasi: FastAPI (kecuali `/health`), httpx, SQLAlchemy, dan Pydantic AI (request model, tool, dan token). Isi prompt hanya ikut dikirim kalau `OTEL_INCLUDE_LLM_CONTENT=true`. Setiap baris log membawa `trace_id` dan `span_id`.
- **Logfire:** kalau `LOGFIRE_TOKEN` diisi, Logfire SDK yang mengonfigurasi OTel dan mengirim ke Logfire, serta ke OTLP juga kalau endpoint-nya diisi. Span FastAPI tetap memakai instrumentor OTel, karena integrasi FastAPI milik Logfire tertinggal dari rilis FastAPI.
- **Prometheus `/metrics`** di port internal terpisah (`METRICS_PORT`, 9464). Metriknya: `http_requests_total` dan `http_request_duration_seconds` (label berupa template route, bukan path mentah), `llm_tokens_total{module,model,kind}`, dan `inference_duration_seconds{predictor}`.
- **Sentry** (`SENTRY_DSN`) menerima exception tak terduga, yaitu error 500 dan stream yang gagal, lewat `report_exception`. `DomainError` tidak dilaporkan, dan body request tidak pernah dikirim.
- **Instrumentasi SQLAlchemy dilewati dengan peringatan** kalau versi SQLAlchemy yang terpasang belum didukung oleh library instrumentasinya.

## Alternatif yang ditolak

- **Logfire sebagai satu-satunya jalur:** mengikat project ke satu vendor.
- **Metrik di port API:** endpoint `/metrics` jadi terekspos ke publik.

## Konsekuensi

- Positif: biaya token, latensi, dan error terlihat per modul dan per model, dengan backend observability apa pun.
- Negatif: library instrumentasi kadang tertinggal dari rilis library yang diinstrumentasinya, sehingga perlu dicek setiap upgrade.
- Yang harus dijaga: jangan memakai label metrik dengan kardinalitas tinggi (misalnya user id atau path mentah), dan isi prompt tetap mati secara default.
