# BE Skripsi - CassavaGuard API

Backend API berbasis Flask + TensorFlow untuk klasifikasi penyakit daun singkong menggunakan model EfficientNetB0 + CBAM.

## Requirement yang perlu diinstal

Sebelum menjalankan proyek, pastikan perangkat Anda sudah memiliki:

- Python 3.10+ (disarankan Python 3.10)
- pip (biasanya sudah ikut terinstall saat menginstal Python)
- Git (opsional, tapi disarankan untuk clone project)
- VS Code (opsional, tapi direkomendasikan)

## Cara install Python di Windows

1. Buka situs resmi Python: https://www.python.org/downloads/
2. Unduh versi Python 3.10 (disarankan).
3. Jalankan installer yang sudah diunduh.
4. **PENTING:** Centang opsi **"Add Python to PATH"** saat instalasi.
5. Ikuti langkah instalasi sampai selesai.
6. Setelah selesai, buka Terminal/PowerShell lalu cek versi:

```bash
python --version
pip --version
```

Jika keluar versi Python dan pip, berarti instalasi berhasil.

## Cara clone dan install project

Buka terminal di folder yang diinginkan, lalu jalankan:

```bash
git clone https://github.com/Alvarizqi09/be-skripsi-sandya.git
cd be-skripsi
```

### Membuat Virtual Environment (disarankan)

```bash
python -m venv venv
```

Aktifkan virtual environment:

- **Windows (PowerShell):**
```bash
.\venv\Scripts\Activate.ps1
```

- **Windows (CMD):**
```bash
.\venv\Scripts\activate.bat
```

### Install dependencies

```bash
pip install -r requirements.txt
```

## Daftar dependencies

| Package | Versi | Keterangan |
|---------|-------|------------|
| Flask | 3.1.0 | Web framework untuk API |
| Flask-CORS | 5.0.1 | Mengizinkan request dari frontend (CORS) |
| TensorFlow CPU | 2.21.0 | Library deep learning untuk menjalankan model |
| Pillow | 11.1.0 | Library untuk memproses gambar |
| NumPy | >=1.26.4 | Library untuk komputasi numerik |
| Gunicorn | 23.0.0 | WSGI server untuk production |

## File model yang dibutuhkan

Pastikan file-file berikut ada di dalam folder `be-skripsi/`:

- `config.json` — Arsitektur model (JSON)
- `model.weights.h5` — Bobot/weights model hasil training

ganti bagian :

```
WEIGHTS_PATH = os.environ.get(
    "WEIGHTS_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "{nama_file}")
)

```

> **Catatan:** File `{nama_file}` berukuran besar (~51 MB) dan mungkin tidak disertakan di Git. Pastikan file ini sudah tersedia sebelum menjalankan server.

## Cara menjalankan project

Untuk menjalankan server dalam mode development:

```bash
python app.py
```

Server akan berjalan di:

```
http://localhost:5000/
```

## Troubleshooting

- Jika port 5000 sudah dipakai, ganti dengan environment variable `PORT`:
  ```bash
  set PORT=8000
  python app.py
  ```

- Jika ada error terkait dependency, coba hapus virtual environment dan install ulang:

  **Windows PowerShell:**
  ```bash
  Remove-Item -Recurse -Force venv
  python -m venv venv
  .\venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  ```

- Jika TensorFlow error saat install, pastikan menggunakan Python 3.10 (versi yang paling kompatibel).

- Jika muncul error `ModuleNotFoundError`, pastikan virtual environment sudah aktif (ada tulisan `(venv)` di awal terminal).

## Struktur singkat project

- `app.py` — File utama API server
- `config.json` — Arsitektur model (JSON format)
- `model.weights.h5` — Bobot model hasil training
- `requirements.txt` — Daftar dependency Python
- `Dockerfile` — Konfigurasi untuk deploy via Docker
- `venv/` — Virtual environment (tidak masuk Git)
