# 0008. Runtime: Python 3.13 (uv-managed), FastAPI, extras per modul

- **Status:** Diterima
- **Tanggal:** 2026-12-12

## Konteks

Template harus mudah di-setup, sama persis antara lokal, CI, dan Docker, dan image-nya tidak boleh membawa dependensi modul yang tidak dipakai. onnxruntime, SDK provider LLM, boto3, dan SQLAlchemy bersama-sama membuat image lebih dari 700 MB.

## Keputusan

- **Python 3.13 dari uv** (`python-preference = "only-managed"`), sehingga semua modul stdlib tersedia (sebagian build pyenv tidak menyertakan `lzma`). Image Docker memakai Python bawaan `python:3.13-slim`.
- **uv** dipakai untuk environment, lockfile (`uv.lock`), dan build backend (`uv_build`). **Makefile** menjadi titik masuk semua perintah.
- **FastAPI** (SSE bawaan sejak 0.16x), Pydantic v2, pydantic-settings, dan structlog. Semua konfigurasi dibaca lewat kelas settings, tidak pernah lewat `os.environ` langsung.
- **Dependensi dipecah per modul** dalam extras `chat`, `rag`, `inference`, `agents`, dan `observability`, dengan `all` sebagai gabungannya. Dockerfile memakai `--build-arg EXTRAS=…`, dan rilis mempublikasikan image `all`. Kalau sebuah modul diaktifkan tanpa extra-nya, app gagal start dengan pesan yang menyebutkan extra yang harus dipasang.
- **Kualitas kode dijaga oleh** ruff (lint + format), mypy strict, import-linter, pytest (unit/API tanpa database, integrasi dengan Postgres sungguhan), pre-commit, dan Conventional Commits.
- **Image Docker:** multi-stage, user non-root (uid 10001), `HEALTHCHECK`, dan `APP_ENV=production` secara default, sehingga mock dan secret kosong ditolak.

## Alternatif yang ditolak

- **Poetry atau pip-tools:** lebih lambat, dan tidak mengelola versi Python sendiri.
- **Satu set dependensi untuk semua modul:** lebih sederhana, tapi image selalu besar.
- **Litestar:** bagus, tapi ekosistem dan contoh FastAPI jauh lebih luas.

## Konsekuensi

- Positif: `make install` lalu `make dev` langsung jalan dengan mock, dan image bisa dirampingkan per project.
- Negatif: setiap dependensi baru harus dimasukkan ke extra yang tepat.
- Yang harus dijaga: import library berat hanya boleh dilakukan di dalam modul yang membutuhkannya. Test lazy-import menjaga aturan ini.
