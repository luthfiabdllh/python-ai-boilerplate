# 0005. RAG di PostgreSQL + pgvector dengan hybrid search

- **Status:** Diterima
- **Tanggal:** 2026-12-12

## Konteks

RAG membutuhkan penyimpanan chunk dan vektor, pencarian yang tetap andal untuk istilah teknis, kode, dan angka, serta jawaban yang tidak mengarang. Stack backend sudah memakai PostgreSQL, sehingga menambah vector DB terpisah berarti satu sistem lagi yang harus dioperasikan.

## Keputusan

- **Penyimpanan di PostgreSQL + pgvector,** dengan schema `rag` (tabel `documents` dan `chunks`), index HNSW (cosine), dan full-text search memakai `tsvector` konfigurasi `simple` (tanpa stemming, cocok untuk banyak bahasa). Ada kolom `namespace` di setiap tabel. Migrasi dikelola Alembic dan tidak pernah dijalankan saat app startup.
- **Input hanya teks dan markdown.** Ekstraksi dari PDF atau DOCX menjadi tanggung jawab caller.
- **Ingest bersifat upsert per `(namespace, externalId)`.** Konten dengan hash yang sama dilewati tanpa biaya embedding, dan versi dicek secara optimistic.
- **Chunking per heading markdown,** lalu jendela sekitar `RAG_CHUNK_SIZE` token (estimasi 4 karakter per token) dengan overlap. Judul dokumen dan heading ikut dimasukkan ke teks yang di-embed.
- **Pencarian hybrid:** ranking vektor dan ranking kata kunci (tsquery OR) digabung dengan Reciprocal Rank Fusion. Reranker sudah disiapkan sebagai port, dengan implementasi default yang tidak mengubah urutan.
- **Guardrail "tidak ditemukan".** Chunk dengan cosine similarity di bawah `RAG_MIN_SIMILARITY` tidak dipakai sebagai sumber. Kalau tidak ada sumber yang tersisa, layanan mengembalikan pesan "tidak ditemukan" tanpa memanggil LLM. Prompt mewajibkan sitasi `[n]`, dan sitasi divalidasi terhadap daftar sumber.
- **Dimensi vektor dikunci oleh migrasi** (`RAG_EMBEDDING_DIMENSIONS`). App menolak start kalau dimensi kolom tidak cocok, dan tetap start (readiness 503) kalau database belum bisa dihubungi.

## Alternatif yang ditolak

- **Qdrant atau vector DB khusus:** tambah satu service, padahal pgvector sudah cukup untuk sebagian besar ukuran data.
- **Pencarian vektor saja:** sering meleset untuk kode, nama, dan angka.
- **Upload dan parsing file di layanan:** image jadi berat dan permukaan serangannya lebih luas.

## Konsekuensi

- Positif: satu database, transaksi biasa, dan backup yang sama dengan backend.
- Negatif: mengganti model atau dimensi embedding berarti membuat migrasi baru dan melakukan ingest ulang. Ambang similarity bergantung pada model, jadi harus disetel dengan evals.
- Yang harus dijaga: semua query wajib difilter per namespace, karena tidak ada pencarian lintas namespace.
