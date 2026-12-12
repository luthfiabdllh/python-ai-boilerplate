# 0001. Modular monolith yang siap dipecah

- **Status:** Diterima
- **Tanggal:** 2026-12-12

## Konteks

Layanan AI ini dipakai di banyak project dengan kebutuhan berbeda. Ada project yang cuma perlu chat, ada yang perlu RAG dan agent, dan ada yang hanya menjalankan model ONNX. Kalau setiap kemampuan dijadikan service terpisah sejak awal, biaya deploy, observability, dan kontrak antar-service jadi mahal. Sebaliknya, satu aplikasi tanpa batas yang jelas sulit dipecah ketika satu bagian, misalnya inference, perlu di-scale sendiri. Template pasangannya, `nest-boilerplate`, sudah memakai pendekatan modular monolith.

## Keputusan

Satu aplikasi FastAPI dan satu deployable. Setiap modul di `src/app/modules/*` diperlakukan seperti calon service:

- **Modul diaktifkan lewat env.** Daftarnya di `MODULES=chat,rag,…`. Modul yang mati tidak di-import sama sekali, dan ini dicek oleh test.
- **Modul tidak boleh saling import.** Komunikasi lintas modul hanya lewat `CommandBus`, `QueryBus`, dan `EventBus` in-process, dengan kontrak berupa dataclass biasa di `app/shared/contracts/<modul>.py`.
- **Satu modul, satu tempat registrasi.** Setiap modul mendaftarkan semua miliknya (adapter, handler, route, health check, lifespan) lewat `module.py`.
- **Data per modul.** Setiap modul punya schema PostgreSQL sendiri, tanpa foreign key lintas schema.
- **Batas dicek otomatis.** import-linter (`make arch`) menjaga semua aturan di atas di CI dan di hook pre-commit.
- **Event in-process dulu.** Event masih dikirim lewat `InProcessEventBus` (at-most-once), di balik port `EventPublisher`. Kalau kelak butuh jaminan pengiriman, transactional outbox bisa dipasang tanpa mengubah handler.

## Alternatif yang ditolak

- **Service terpisah per kemampuan:** biaya operasionalnya tidak sebanding untuk sebagian besar project.
- **Struktur flat (`routers/`, `services/`):** cepat di awal, tapi tidak ada batas antar-fitur sehingga coupling tumbuh diam-diam.

## Konsekuensi

- Positif: satu modul bisa dimatikan, dihapus, atau dipindah jadi service sendiri (lihat [extraction.md](../extraction.md)) tanpa menyentuh modul lain.
- Negatif: kontrak di `shared/contracts` harus dirancang dengan sengaja, dan ada sedikit boilerplate (bus, registrasi).
- Yang harus dijaga: jangan pernah mem-bypass bus dengan import langsung antar-modul. CI akan gagal kalau itu terjadi.
