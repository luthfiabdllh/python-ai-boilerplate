# 0003. Pydantic AI sebagai lapisan LLM, model dipilih lewat alias

- **Status:** Diterima
- **Tanggal:** 2026-12-12

## Konteks

Bagian yang paling mudah salah kalau ditulis sendiri adalah loop agent, tool calling, structured output tervalidasi, streaming, retry, approval tool, dan MCP. Template ini juga harus mendukung beberapa provider (OpenAI, endpoint OpenAI-compatible seperti Ollama/vLLM, dan Gemini), serta bisa berjalan tanpa API key saat dev dan test.

## Keputusan

- **Pydantic AI hanya dipakai di lapisan `infrastructure`.** Domain dan application berbicara lewat port milik modul (`ChatModel`, `AnswerModel`, `AgentRunner`, `Embedder`).
- **Lapisan LLM bersama ada di `app/core/llm`.** Isinya `LlmSettings` (`LLM_*`), `LlmCatalog`, `Providers` (satu client per provider), pembuat embedder, model `mock:*`, dan pemetaan error provider ke kode tetap `LLM_*`.
- **Model dipilih lewat alias, bukan nama model.** Contohnya `LLM_MODELS=default=openai:gpt-5.2,fast=google:gemini-3-flash`. Caller hanya memilih dari allowlist alias ini, jadi ganti provider tidak mengubah kontrak.
- **Model mock untuk dev dan test, dilarang di produksi.** `mock:*` menggema pesan user atau menghasilkan data contoh yang valid sesuai skema. Embedding mock memakai feature hashing, karena `TestEmbeddingModel` bawaan selalu mengembalikan vektor konstan.
- **Banner dan pengecekan versi harian Pydantic AI dimatikan,** karena menulis ke stdout dan membuat koneksi keluar.
- **`LlmCatalog(overrides=…)`** bisa menukar model di balik sebuah alias, misalnya dengan `FallbackModel` lintas provider atau `FunctionModel` di test.

## Alternatif yang ditolak

- **Port sendiri dengan SDK resmi masing-masing provider:** kontrol penuh, tapi tool loop, streaming, dan structured output harus dipelihara sendiri.
- **LiteLLM:** dependensinya besar, dan abstraksinya lebih tipis untuk fitur khas tiap provider.

## Konsekuensi

- Positif: satu API untuk semua provider. `TestModel` dan `FunctionModel` membuat test deterministik, dan instrumentasi OTel sudah tersedia.
- Negatif: rilis Pydantic AI cepat, jadi upgrade harus disertai test.
- Yang harus dijaga: error provider tidak pernah bocor ke caller. Semuanya lewat `translate_llm_errors`.
