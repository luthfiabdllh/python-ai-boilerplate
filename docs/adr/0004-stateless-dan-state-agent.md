# 0004. Layanan stateless; riwayat agent dikembalikan sebagai state bertanda tangan

- **Status:** Diterima
- **Tanggal:** 2026-12-12

## Konteks

Riwayat percakapan berisi data user, dan backend (nest-boilerplate) sudah punya user, izin akses, retensi data, dan database-nya. Kalau layanan AI juga menyimpan percakapan, data user tersebar di dua tempat dan scaling jadi lebih sulit. Masalahnya, agent butuh riwayat lengkap (tool call dan hasilnya), bukan hanya teks, dan riwayat itu menentukan apa yang dipercaya model. Riwayat yang dipalsukan bisa menyisipkan hasil tool palsu.

## Keputusan

- **Layanan tidak menyimpan percakapan.** Chat dan RAG menerima riwayat `role/content` dari caller.
- **Agent mengembalikan `state` opak.** Isinya riwayat lengkap Pydantic AI, dikompresi (zlib) dan ditandatangani HMAC-SHA256 dengan `AGENTS_STATE_SECRET`. Tanda tangannya terikat ke nama agent. Caller menyimpannya apa adanya dan mengirimkannya kembali di giliran berikutnya atau saat menjawab approval.
- **State yang tidak valid ditolak** dengan `AGENT_STATE_INVALID`: tanda tangan salah, berasal dari agent lain, terlalu besar, atau dekompresinya melebihi batas.
- **Approval manusia untuk tool berefek samping** (`requires_approval`, dan server MCP secara default). Run berhenti dengan status `awaiting_approval`, lalu caller mengirim keputusannya bersama `state`.

## Alternatif yang ditolak

- **Tabel percakapan di layanan AI:** data user terduplikasi dan layanan jadi stateful.
- **Riwayat role/content saja untuk agent:** agent lupa hasil tool di giliran sebelumnya.
- **State tanpa tanda tangan:** hasil tool bisa dipalsukan oleh siapa pun yang bisa mengubah state, misalnya kalau backend meneruskannya lewat frontend.

## Konsekuensi

- Positif: layanan bisa di-scale horizontal tanpa sticky session, dan retensi data sepenuhnya diatur backend.
- Negatif: payload request agent membesar seiring panjang percakapan (dibatasi `AGENTS_MAX_STATE_BYTES`). Mengganti secret membuat state yang sedang berjalan tidak valid.
- Yang harus dijaga: `AGENTS_STATE_SECRET` wajib diisi di produksi, dan nilainya diperlakukan seperti kredensial.
