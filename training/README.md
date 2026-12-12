# Training (offline)

Skrip di folder ini menghasilkan file ONNX dan entri `manifest.json` yang dibaca oleh modul `inference`. Folder ini tidak ikut masuk ke image Docker.

| Skrip | Predictor | Dependensi |
|---|---|---|
| `tabular_classifier.py` | `tabular-classifier` | `uv sync --group training` |
| `forecast.py` | `forecast` | `uv sync --group training` |
| `image_classifier.py` | `image-classifier` | + `--with torch --with torchvision` |
| `object_detector.py` | `object-detector` | + `--with ultralytics` (cek lisensi AGPL) |

```bash
uv sync --group training
uv run python training/tabular_classifier.py            # → .models/ + manifest.json
uv run python training/forecast.py --version 1.1.0
INFERENCE_MODEL_SOURCE=local make dev                    # layani dari .models/

# ke S3 (memakai env INFERENCE_S3_*); model diunggah dulu, manifest terakhir.
# Lokal: SeaweedFS (S3 API) di :8333, bucket dibuat otomatis saat upload.
docker compose --profile s3 up -d seaweedfs
uv run python training/tabular_classifier.py --upload
curl -X POST localhost:8000/v1/inference/models/reload -H 'content-type: application/json' -d '{}'
```

Aturan:
- **Metadata adalah kontrak.** Urutan `features`, `labels`, `input_size`, `window`, dan `horizon` di manifest dipakai predictor saat runtime. Melatih ulang dengan fitur atau label yang berbeda tidak memerlukan perubahan kode.
- **Naikkan `--version` setiap kali melatih ulang.** Endpoint reload hanya mengganti model yang SHA-256-nya berubah. Kalau versi baru gagal dimuat, versi lama tetap dipakai.
- **Split data berdasarkan waktu** untuk data time series. Jangan melatih dengan data dari masa depan.
