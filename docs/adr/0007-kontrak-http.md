# 0007. Kontrak HTTP: envelope, kode error, SSE, X-Api-Key

- **Status:** Diterima
- **Tanggal:** 2026-12-12

## Konteks

Caller utamanya adalah nest-boilerplate. Supaya backend bisa memperlakukan layanan AI seperti module internal, bentuk respons, kode error, request id, dan health check harus sama dengan Nest.

## Keputusan

- **Envelope `{ success, data, error, meta }`** dengan JSON camelCase. Route mengembalikan `ApiResponse[T]` lewat `ok(...)` secara eksplisit, supaya skema OpenAPI menampilkan payload yang sebenarnya.
- **Kode error string yang stabil** (`app/shared/errors.py`), tidak pernah diganti nama atau dipakai ulang. `DomainError(kind, code, message, details)` dipetakan ke status HTTP berdasarkan `kind`. Error tak terduga menjadi 500 `INTERNAL_ERROR` tanpa membocorkan pesan aslinya.
- **`X-Request-Id`** dipakai ulang kalau formatnya valid, dan dibuat baru (UUID v7) kalau tidak. Nilainya ikut di setiap respons, baris log, dan event error SSE.
- **Health:** `/health/live` (versi aplikasi) dan `/health/ready` (format terminus, hanya untuk modul yang aktif). Keduanya tanpa API key dan tanpa envelope.
- **Auth service-to-service lewat `X-Api-Key`** (`API_KEYS`, bisa berisi lebih dari satu untuk rotasi, dibandingkan secara constant-time). Wajib diisi di produksi.
- **Streaming memakai SSE** dengan event `start` → `delta`* → `done` atau `error`; agent menambahkan event `tool_call` dan `tool_result`. Request yang tidak valid ditolak sebagai JSON biasa sebelum stream dimulai, karena validasinya dilakukan di dependency FastAPI.
- **Body di atas `MAX_REQUEST_BYTES` ditolak** dengan 413 sebelum dibaca, termasuk body chunked.
- **`openapi.json` di-commit,** dan CI gagal kalau snapshot itu basi (`make openapi`).

## Alternatif yang ditolak

- **Envelope dibangun otomatis oleh middleware:** skema OpenAPI jadi tidak akurat.
- **Format stream Vercel AI SDK atau AG-UI:** mengikat kontrak ke satu klien frontend. Backend Nest yang menjadi perantara lebih mudah memakai SSE sederhana.
- **JWT pengguna:** layanan ini tidak dipanggil langsung oleh pengguna. Rate limit juga diserahkan ke Nest atau gateway.

## Konsekuensi

- Positif: Nest dan Next bisa menghasilkan tipe dari `openapi.json`, dan kode error bisa langsung dipakai di logika caller.
- Yang harus dijaga: tambahkan kode error baru di `shared/errors.py` dan jalankan `make openapi` setiap kali route atau skema berubah.
