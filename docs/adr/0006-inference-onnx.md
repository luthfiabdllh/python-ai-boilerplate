# 0006. Inference ONNX lewat predictor bertipe dan manifest bersertifikat SHA-256

- **Status:** Diterima
- **Tanggal:** 2026-12-12

## Konteks

Model klasik dan model vision (scikit-learn, XGBoost, PyTorch, YOLO) dilatih secara offline, lalu harus dilayani dengan latensi rendah, versi yang jelas, dan tanpa membawa framework training ke image produksi. Model juga sering dilatih ulang. Kalau urutan fitur atau label berubah tanpa ketahuan, prediksinya salah secara diam-diam.

## Keputusan

- **Semua model dalam format ONNX,** dijalankan dengan onnxruntime CPU (GPU bisa diaktifkan lewat execution provider).
- **Manifest (`manifest.json`) mencatat setiap model:** nama, versi, file, sha256, dan `metadata` (fitur, label, `input_size`, window, horizon). Manifest ditulis oleh skrip di `training/`.
- **Sumber model:** S3-compatible (AWS S3, MinIO, R2, dan SeaweedFS untuk dev), folder lokal, atau mock. Setiap file diverifikasi SHA-256 sebelum dimuat.
- **Predictor bertipe terdaftar di kode,** generik per jenis task (tabular, forecast, klasifikasi gambar, deteksi YOLO). Semua detail spesifik model dibaca dari metadata, sehingga melatih ulang tidak mengubah kode.
- **Model dimuat dan di-warm-up saat startup** (readiness menunggu). Endpoint `POST /v1/inference/models/reload` mengganti model hanya kalau checksum-nya berubah. Versi baru disiapkan penuh dulu, dan kalau gagal, versi lama tetap dipakai.
- **Inferensi berjalan di thread** dengan batas konkurensi dan timeout. Slot konkurensi baru dilepas saat thread benar-benar selesai.

## Alternatif yang ditolak

- **Endpoint tensor generik:** caller harus tahu layout tensor, dan urutan fitur bisa salah tanpa ketahuan.
- **Menyajikan model langsung dari PyTorch atau scikit-learn:** image jauh lebih besar dan ada risiko mismatch versi library.
- **Polling manifest otomatis:** perubahan versi jadi kurang terkendali dibanding reload eksplisit.

## Konsekuensi

- Positif: model baru cukup berupa file ONNX + entri manifest, bisa diaudit lewat checksum, dan rollback cukup dengan mengembalikan entri manifest.
- Negatif: setiap jenis task baru butuh predictor baru, dan operator yang tidak didukung ONNX harus diganti saat ekspor.
- Yang harus dijaga: naikkan versi setiap kali melatih ulang, unggah model lebih dulu dan manifest terakhir, dan cek lisensi model pretrained (Ultralytics memakai AGPL).
