# 0002. Hexagonal + CQRS per modul

- **Status:** Diterima
- **Tanggal:** 2026-12-12

## Konteks

Kode AI cepat terikat ke SDK. Provider LLM berganti, library embedding berubah, dan format model berkembang. Kalau logika bisnis langsung memanggil SDK, mengganti provider berarti merombak semuanya, dan test jadi lambat serta mahal. Selain itu, struktur modul sengaja disamakan dengan nest-boilerplate supaya tim berpindah antar-template tanpa belajar ulang.

## Keputusan

Setiap modul punya empat lapisan, dan aturan import-nya dicek oleh import-linter:

| Lapisan | Isi | Tidak boleh import |
|---|---|---|
| `domain` | entity, value object, aturan bisnis, error domain | framework apa pun, `app.core` |
| `application` | command/query + handler, port (`Protocol`) | `pydantic_ai`, `fastapi`, `sqlalchemy`, `httpx`, `app.core.llm`, `app.core.http` |
| `infrastructure` | adapter: Pydantic AI, SQLAlchemy, boto3, onnxruntime | — |
| `presentation` | router FastAPI, skema request/response | `infrastructure` |

- **Route hanya meneruskan ke bus.** Route memanggil `CommandBus` atau `QueryBus`, dengan satu use case = satu command/query + satu handler. Menghasilkan jawaban LLM dihitung sebagai command karena punya biaya, meskipun tidak mengubah data.
- **Composition root manual tanpa library DI.** `module.py` merakit adapter dari settings, dan test menggantinya lewat argumen constructor (misalnya `RagModule(repository=InMemoryDocumentRepository())`).

## Alternatif yang ditolak

- **Modul per fitur tanpa port (vertical slice ringan):** lebih sedikit file, tapi service langsung memanggil SDK sehingga ganti provider dan pengujian jadi sulit.
- **Library DI (dependency-injector, dishka):** menambah magic. Merakit dependensi secara eksplisit sudah cukup dan lebih mudah dibaca.

## Konsekuensi

- Positif: provider, storage, dan runtime bisa diganti per adapter. Test unit memakai fake tanpa jaringan.
- Negatif: lebih banyak file dan lapisan, bahkan untuk fitur kecil. Generator `make new-module` mengurangi biaya ini.
- Yang harus dijaga: lapisan domain bebas framework, dan logika bisnis tidak boleh bocor ke router.
