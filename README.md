# BrainHealth — Brain Tumor MRI Detection

Full-stack web application for 4-class brain MRI tumor screening (**Glioma**, **Meningioma**, **Pituitary**, and **No Tumor**) powered by a VGG16-based TensorFlow/Keras model (`Model/model.keras`), Flask API backend, and responsive Bootstrap 5 frontend.

> **Medical Disclaimer:** This project is intended strictly for educational, research, and screening-assistance purposes. It is **not** a medical diagnosis tool.

---

## Project Structure

```text
BrainTumour Detection/
├── Model/
│   └── model.keras          # Trained Keras VGG16 4-class model (128x128 RGB input)
├── backend/
│   ├── app.py               # Production Flask server + REST API
│   ├── index.html           # Bootstrap 5 frontend
│   ├── css/
│   │   └── style.css        # Clinical UI theme & PACS viewer styles
│   ├── jss/
│   │   └── main.js          # Upload, viewer controls, API client & reports
│   └── static/              # Images & sample MRI scan
├── requirements.txt         # Python dependencies
├── Procfile                 # Gunicorn start command (Render / Railway / Heroku)
├── Dockerfile               # Container image for cloud deployment
└── .gitignore / .dockerignore
```

---

## Run Locally (Windows PowerShell)

1. Install dependencies (if not already installed):
   ```powershell
   pip install -r requirements.txt
   ```
2. Start the integrated Flask server (serves both frontend and ML API):
   ```powershell
   python backend/app.py
   ```
   Or using Waitress (recommended production WSGI server on Windows):
   ```powershell
   waitress-serve --listen=0.0.0.0:5000 --chdir=backend app:app
   ```
3. Open **http://127.0.0.1:5000** in your browser.
   The navbar status badge will automatically turn green (**Live API**) once `/api/health` confirms `model.keras` is loaded.

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Serves `index.html` frontend |
| `GET` | `/api/health` | Returns model status, `input_size`, and `classes` |
| `POST` | `/api/predict` *(aliases: `/predict`, `/`)* | Accepts `multipart/form-data` with field `file` (`PNG`, `JPG`, `WebP`, max 10 MB) |
| `POST` | `/api/support` | Validates and logs support inquiries as JSON |

Example response from `POST /api/predict`:
```json
{
  "prediction": "Tumor: Glioma",
  "class": "Glioma",
  "confidence": 96.42,
  "probabilities": {
    "Pituitary": 1.12,
    "No Tumor": 0.31,
    "Meningioma": 2.15,
    "Glioma": 96.42
  },
  "input_size": [128, 128],
  "original_size": [449, 550],
  "inference_ms": 148,
  "filename": "brain_mri.jpg"
}
```

---

## Deployment

### Docker
```bash
docker build -t brainhealth-mri .
docker run -p 5000:5000 brainhealth-mri
```

### Render / Railway / Heroku
The included `Procfile` starts Gunicorn with 1 worker and 4 threads (keeps memory usage low for the 128 MB Keras model):
```bash
gunicorn --chdir backend app:app --bind 0.0.0.0:${PORT:-5000} --workers 1 --threads 4 --timeout 120
```

### Environment Variables (Optional)
- `MODEL_PATH` — Override path to `model.keras`
- `CLASS_LABELS` — Comma-separated label override in model output index order (default: `Pituitary,No Tumor,Meningioma,Glioma`)
- `MAX_UPLOAD_MB` — Max upload file size in MB (default: `10`)
- `CORS_ORIGINS` — Allowed cross-origin URLs (default: `*`)
- `PORT` / `HOST` — Bind address (default: `0.0.0.0:5000`)
