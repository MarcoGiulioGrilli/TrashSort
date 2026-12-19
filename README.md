# TrashSort: which bin does it go in?

TrashSort tells a citizen which recycling container a waste item goes in from a single photo.
A MobileNetV2 network, fine-tuned on TrashNet, classifies the photo into six materials
(cardboard, glass, metal, paper, plastic, trash). A rules module maps the material to the container
of the municipality (Madrid by default).

**Course:** Software Engineering for Deep Learning, Universidad Politécnica de Madrid, AY 2026/2027 (Prof. Sira Vegas)
**Group:** Carolina Garza Bravo · Daniel Alfredo Aucatoma Guaman · Marco Giulio Grilli

| Milestone | Content | Where |
|---|---|---|
| 1 | Problem, requirements, architecture, Model Card (MobileNetV2) and Data Card (TrashNet) | [Milestone 1 report](docs/Milestone1_report.pdf), [presentation](docs/TrashSort_Milestone1.pdf) |
| 2 | Fine-tuning with a Design of Experiments (3² factorial with blocks, 45 runs) and final model | [Milestone 2 report](docs/Milestone2_report.pdf), [presentation](docs/TrashSort_Milestone2.pdf), [`training/`](training), [`results/`](results) |
| 3 | User interface and Docker container | this README, [`app/`](app), [`Dockerfile`](Dockerfile), [Milestone 3 report](docs/Milestone3_report.pdf), [presentation](docs/TrashSort_Milestone3.pdf) |

<p align="center"><img src="docs/screenshots/m_home.png" width="230" alt="Start screen"> <img src="docs/screenshots/m_result.png" width="230" alt="Confident result"> <img src="docs/screenshots/m_unsure.png" width="230" alt="Unsure result"></p>

---

## Documentation

| Document | Content |
|---|---|
| [Milestone 1 report](docs/Milestone1_report.pdf) | Problem and context, functional and non-functional requirements (FR1–FR7, NFR1–NFR7), architecture, choice of the model, Model Card of MobileNetV2, Data Card of TrashNet |
| [Milestone 2 report](docs/Milestone2_report.pdf) | Design of Experiments for fine-tuning: factors and levels, randomisation, ANOVA with blocks, assumptions (Shapiro-Wilk, Levene), Tukey HSD, estimated marginal means, final model and its Model Card |
| [Milestone 3 report](docs/Milestone3_report.pdf) | Deployment architecture, DL component in production (TFLite, parity check, threshold, versioning), user interface, REST API, Docker packaging, verification (tests, end-to-end evaluation, photos from outside TrashNet, requirements), limitations |
| Presentations: [Milestone 1](docs/TrashSort_Milestone1.pdf) · [Milestone 2](docs/TrashSort_Milestone2.pdf) · [Milestone 3](docs/TrashSort_Milestone3.pdf) | Slides presented in class for each milestone (PDF) |
| [VERIFICATION.md](VERIFICATION.md) | Checklist and results of the Docker test on the 6 laptops |
| [UI screenshots](docs/screenshots) | Citizen interface (phone and desktop) and admin page |

---

## 1. Quick start (run the app with Docker)

**You only need [Docker Desktop](https://www.docker.com/products/docker-desktop/)** (Windows, macOS Intel or Apple Silicon, Linux).
Start Docker Desktop, then in a terminal:

```bash
git clone https://github.com/MarcoGiulioGrilli/TrashSort.git
cd TrashSort
docker build -t trashsort:1.0 .
docker run --rm -p 8000:8000 trashsort:1.0
```

### Run with Docker Compose

Save this as `docker-compose.yml` to run the published v1.0.0 image without building it locally:

```yaml
services:
  trashsort:
    image: ghcr.io/marcogiuliogrilli/trashsort:v1.0.0
    ports:
      - "8000:8000"
    environment:
      ADMIN_TOKEN: "trashsort-admin"
      CONFIDENCE_THRESHOLD: "0.6"
    volumes:
      - trashsort-data:/data

volumes:
  trashsort-data:
```

From the folder containing `docker-compose.yml`, start the app with:

```bash
docker compose up -d
```

Open http://localhost:8000. Compose stores app data in a named volume, so feedback and admin mapping changes persist between restarts.

To stop the app:

```bash
docker compose down
```

Without git: on the repository page click **Code → Download ZIP**, unzip it and open a terminal inside the folder.

The first build needs internet and takes 1–3 minutes. The app is ready when the terminal shows
`Uvicorn running on http://0.0.0.0:8000`.

| Page | URL |
|---|---|
| App | http://localhost:8000 |
| Admin page (token `trashsort-admin`) | http://localhost:8000/admin |
| API documentation (Swagger, needs internet) | http://localhost:8000/docs |

Stop it with **Ctrl+C**.

### How to use it
1. Click **Take or choose a photo** or drag a photo into the box. On a phone the button opens the camera.
   No photo at hand? Click one of the six **test photos** below the box (in order: cardboard, glass, metal, paper, plastic, trash).
2. The app shows the **container**, in its colour, with a short explanation, the material and the confidence.
   **Details** shows the six probabilities, the inference time and the model version.
3. If the confidence is below 60%, the app says **"We're not sure"** and shows the two most likely materials with their containers.
4. Answer **Was this right?** The photo is kept only if you tick the consent box.
5. On the **admin page** you can see usage statistics (requests, predicted classes, low-confidence share,
   user corrections, inference time) and edit the container of each material.

### Troubleshooting
| Problem | Solution |
|---|---|
| `Cannot connect to the Docker daemon` / `docker: command not found` | Start Docker Desktop (or install it) |
| `port is already allocated` | `docker run --rm -p 8080:8000 trashsort:1.0` and open http://localhost:8080 |
| `failed to read dockerfile` | The terminal is not inside the `TrashSort` folder |
| Build fails while downloading | Check the internet connection and build again |
| No internet on the demo computer | Build on a computer with internet and export the image: `docker save trashsort:1.0 \| gzip > trashsort.tar.gz`, then on the other computer `docker load -i trashsort.tar.gz`. The image only works on the same processor type (Apple Silicon = arm64, Windows/Intel = amd64). For amd64 from an Apple Silicon Mac: `docker buildx build --platform linux/amd64 -t trashsort:1.0 --load .` |

### Options
```bash
# keep feedback and the edited mapping between restarts
docker compose up --build

# change threshold or admin token
docker run --rm -p 8000:8000 -e CONFIDENCE_THRESHOLD=0.7 -e ADMIN_TOKEN=mysecret trashsort:1.0
```

| Variable | Default | Meaning |
|---|---|---|
| `CONFIDENCE_THRESHOLD` | `0.6` | Below it the app answers "not sure" with two alternatives |
| `ADMIN_TOKEN` | `trashsort-admin` | Token of the admin page |
| `MODEL_PATH` | `/app/model/trashsort_mobilenetv2.tflite` | Model file |
| `MODEL_VERSION` | `1.0` | Version stored with every prediction |
| `DATA_DIR` | `/data` | SQLite database, consented photos, edited mapping |

---

## 2. Repository contents

```
TrashSort/
├── README.md                  this file
├── VERIFICATION.md            Docker check on the 6 laptops (our group + assigned group)
├── Dockerfile                 image: python:3.13-slim + app + TFLite model, non-root user, health check
├── .dockerignore              keeps data, training code and docs out of the image
├── docker-compose.yml         same image with a named volume for /data
├── requirements.txt           runtime dependencies (pinned): FastAPI, Uvicorn, LiteRT, Pillow, NumPy
├── requirements-dev.txt       pytest and httpx for tests and evaluation
│
├── app/                       Milestone 3: the application
│   ├── main.py                FastAPI app: REST API, static pages, configuration by environment variables
│   ├── inference.py           DL component: preprocessing (EXIF rotation, RGB, 224×224, [-1,1]) + LiteRT interpreter
│   ├── storage.py             SQLite store: predictions, feedback, consented photos, statistics
│   ├── config/containers.json rules module: material → container, colour, explanation (Madrid)
│   └── static/                web UI (plain HTML/CSS/JS, no external libraries)
│       ├── index.html, app.js, style.css    citizen interface
│       └── admin.html                       admin page (statistics + mapping editor)
├── model/
│   ├── trashsort_mobilenetv2.tflite   deployed model (8.9 MB), used by the app
│   └── trashsort_mobilenetv2.keras    final Keras model from Milestone 2 (16.8 MB)
├── samples/                   one TrashNet test photo per class, shown as "test photos" in the UI
├── tests/test_api.py          17 automated API tests (pytest)
├── eval/
│   ├── evaluate_deployed.py   sends every test image to the running service; accuracy, threshold effect, latency
│   └── results_test_split.json  results on the 380 test images
│
├── data/
│   ├── trashnet/              TrashNet dataset (resized version), 2,527 images in 6 folders
│   ├── split.json             train / validation / test split used in Milestone 2 (70/15/15, stratified, seed 42)
│   └── test_split.json        the 380 test images, input for eval/evaluate_deployed.py
├── weights/mobilenet_v2_1.0_224_no_top.h5   ImageNet weights of MobileNetV2 (starting point of transfer learning)
├── training/                  Milestone 2: training and Design of Experiments
│   ├── doe.py                 feature caching, 45 DoE runs, training of the final model
│   ├── analysis.py            ANOVA (GLM with blocks), assumptions, Tukey, Kruskal-Wallis, EMM, figures
│   ├── final_report.py        per-class metrics and confusion matrix of the final model
│   ├── convert_to_tflite.py   Keras → TFLite conversion + check of identical predictions on the test split
│   └── requirements-training.txt
├── results/                   Milestone 2 results: results.csv (45 runs), ANOVA, Tukey, EMM, final model metrics
│   └── preliminary/           earlier designs (LR 1e-3, LR 3e-4, 2×2×2), kept for traceability
├── figures/                   Milestone 2 figures (boxplots, scatter plots, residuals, EMM, confusion matrix)
└── docs/                      reports and presentations of the 3 milestones, UI screenshots
```

---

## 3. The deep learning component

| | |
|---|---|
| Architecture | MobileNetV2 (ImageNet) + new classification head (GlobalAveragePooling → Dropout → Dense(6, softmax)) |
| Training | Phase 1: head only, Adam 1e-3. Phase 2: fine-tuning of the top 11 layers (block_16 + Conv_1), Adam 1e-4, batch 32, BatchNorm frozen, early stopping on validation loss |
| Data | TrashNet, 2,527 images, split 70/15/15 stratified (seed 42): 1,768 / 379 / 380 |
| Test results | accuracy **85.0%**, macro F1 **0.822** |
| Deployed format | TensorFlow Lite, not quantized, 8.9 MB; identical predictions to the Keras model on all 380 test images |
| Latency | inference median 5.8 ms; full HTTP response median 12 ms (2-vCPU CPU, no GPU) |

The hyper-parameters were chosen with a 3² factorial design with blocks (learning rate {1e-4, 1e-5, 1e-6} ×
fine-tuned layers {11, 38, 64}, 5 blocks, 45 runs). No factor was significant (LR p = 0.232, layers p = 0.891,
interaction p = 0.927), so the cheapest combination (LR 1e-4, 11 layers) was chosen. Details in `docs/Milestone2_report.pdf`.

### Reproduce the training (optional, not needed to run the app)
CPU is enough (features are cached once). From the repository root:
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r training/requirements-training.txt

python training/doe.py prepare --data data/trashnet --weights weights/mobilenet_v2_1.0_224_no_top.h5
python training/doe.py run --lrs 1e-4 1e-5 1e-6       # 45 runs -> results/results.csv (a few hours on CPU)
python training/analysis.py                           # ANOVA, assumptions, Tukey, EMM -> results/, figures/
python training/doe.py final --lr 1e-4 --layers 11 --batch 32   # -> results/trashsort_mobilenetv2.keras
python training/final_report.py                       # confusion matrix, per-class metrics
python training/convert_to_tflite.py --keras results/trashsort_mobilenetv2.keras --out model/trashsort_mobilenetv2.tflite
```
`work/` (cached features, created by `prepare`) is not in the repository.

---

## 4. Tests and evaluation (optional)
```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest tests                                  # 17 tests

# with the container running:
python eval/evaluate_deployed.py --url http://localhost:8000 --split data/test_split.json --out eval/my_results.json
```

## 5. REST API
| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/predict` | Classify a JPEG/PNG (form field `image`, optional `municipality`): class, confidence, container, alternatives if unsure, probabilities, inference time, model version, prediction id |
| POST | `/api/feedback` | Correct class for a prediction id; photo stored only with consent |
| GET | `/api/municipalities` | Municipalities in the rules module |
| GET | `/api/health` | Service and model status |
| GET | `/api/admin/stats` | Usage statistics (header `X-Admin-Token`) |
| GET / PUT | `/api/admin/mapping` | Read / replace the container mapping (header `X-Admin-Token`) |

## 6. Known limitations
- TrashNet photos are taken on a white background; real photos can be harder.
- TrashNet labels soft plastics (bags, wrappers) as *trash*, while Madrid puts them in the yellow container: the model can be wrong with high confidence. User feedback collects these cases for retraining.
- Objects outside the six classes (shoes, textiles, batteries) always get one of the six materials; the confidence usually drops and the app says it is not sure.
- The admin page uses one shared token; the service runs over plain HTTP. Fine for a demo, not for a public deployment.

## 7. Credits and licences
- **TrashNet** dataset: G. Thung and M. Yang, “TrashNet: Dataset of images of trash”, 2016, https://github.com/garythung/trashnet (MIT licence).
- **MobileNetV2**: M. Sandler, A. Howard, M. Zhu, A. Zhmoginov and L.-C. Chen, “MobileNetV2: Inverted residuals and linear bottlenecks”, CVPR 2018, pp. 4510–4520. ImageNet weights distributed with Keras (Apache 2.0).
