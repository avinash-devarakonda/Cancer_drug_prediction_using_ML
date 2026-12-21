# DrugML

**Drug Sensitivity Prediction Using Machine Learning on Integrated COSMIC, DGIdb, and GDSC Data**

DrugML is a local, full-stack Django web application for exploring cancer drug sensitivity prediction with machine learning. It combines genomic feature engineering, six regression algorithms, background training, model evaluation visualizations, user approval workflow, administrator monitoring, and prediction history — all backed by SQLite.

> **Research use only.** Predictions produced by DrugML are computational research estimates. They are **not clinically validated** and must **not** be used to prescribe treatments. The bundled dataset is **synthetic demonstration data**, not real COSMIC, DGIdb, or GDSC records.

---

## 1. Features

- Modern responsive landing page (dark navy/purple scientific theme, animated molecular visuals)
- Registration, login/logout, Django session authentication, strong password validation
- Email/username duplicate prevention and secure password hashing (Django)
- Account approval workflow: new users are **Pending** until an administrator approves them
- Administrator panel for user approval, deactivation, prediction activity, and training monitoring
- User dashboard with model counts, training status, recent predictions, and Chart.js metrics
- Background, non-blocking training of six models:
  1. Random Forest Regression
  2. XGBoost Regression
  3. LightGBM Regression
  4. CatBoost Regression
  5. Artificial Neural Network (TensorFlow/Keras)
  6. Stacking Ensemble Regression
- Metrics: R², MSE, MAE, RMSE
- Evaluation plots: performance comparison, actual vs predicted, residuals, feature importance, evaluation dashboard
- Prediction page with model selection, validation, loading animation, and saved results
- Prediction history with search, date filter, detail view, delete, and CSV export
- Graceful handling of missing datasets/model artifacts
- Synthetic demo dataset clearly labeled as such
- **Desktop GUI (Tkinter)** that reuses the same Django database, models, and ML pipeline as the web app

---

## 2. Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | HTML5, CSS3, JavaScript, Bootstrap 5, Chart.js, Font Awesome |
| Desktop GUI | Python Tkinter (ttk), themed dark scientific interface |
| Backend | Python, Django |
| Database | SQLite |
| ML | NumPy, Pandas, Scikit-learn, TensorFlow/Keras, XGBoost, LightGBM, CatBoost |
| Visualization | Matplotlib, Seaborn, Chart.js |
| Model storage | Joblib (sklearn-style models + ANN preprocessor), Keras HDF5/`.keras` (ANN), JSON metadata |

---

## 3. Project Structure

```text
DrugML/
├── manage.py
├── desktop_gui.py             # Tkinter desktop interface
├── requirements.txt
├── README.md
├── .env.example
├── db.sqlite3                 # created after migrate
├── drugml/
│   ├── settings.py
│   ├── urls.py
│   ├── wsgi.py
│   └── asgi.py
├── users/
│   ├── models.py              # Profile + approval status
│   ├── views.py               # home, auth, admin panel
│   ├── forms.py               # registration/login/profile forms
│   ├── urls.py
│   ├── admin.py
│   ├── context_processors.py
│   ├── apps.py
│   ├── signals.py
│   └── migrations/
├── dashboard/
│   ├── models.py              # TrainingRecord, ModelPerformance, PredictionHistory, Drug/Gene info
│   ├── views.py               # dashboard, training, prediction, history
│   ├── urls.py
│   ├── admin.py
│   ├── apps.py
│   └── migrations/
├── ml_engine/
│   ├── preprocessing.py
│   ├── data_integration.py
│   ├── train_models.py
│   ├── prediction.py
│   ├── evaluation.py
│   ├── model_loader.py
│   └── management/commands/train_models.py
├── datasets/
│   ├── README.md
│   ├── generate_demo_dataset.py
│   └── drugml_demo_dataset.csv      # synthetic demo data
├── trained_models/                   # generated after training
├── media/
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── register.html
│   ├── login.html
│   ├── dashboard.html
│   ├── training.html
│   ├── prediction.html
│   ├── history.html
│   ├── profile.html
│   ├── admin_dashboard.html
│   ├── admin_users.html
│   ├── admin_predictions.html
│   └── partials/
├── static/
│   ├── css/style.css
│   ├── js/main.js
│   └── images/plots/                 # generated evaluation plots
└── tests/                            # sample test cases
```

---

## 4. VS Code Setup and Execution (Windows)

### 4.1 Prerequisites

1. Install **Python 3.10+** from <https://www.python.org/downloads/windows/>.
   - During install, check **Add Python to PATH**.
   - Verify: `python --version`
2. Install **Visual Studio Code** from <https://code.visualstudio.com/>.
3. Install the VS Code extension **Python** (Microsoft).

### 4.2 Open the project

Open VS Code, then:

```powershell
cd C:\Users\DELL\DrugML
code .
```

Select the Python interpreter in VS Code (`Ctrl+Shift+P` → **Python: Select Interpreter**) and choose your virtual environment after creating it below.

### 4.3 Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 4.4 Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For the most reliable pinned ML stack on Python 3.10/3.11, use the alternative lock-style file instead:

```powershell
pip install -r requirements-py310.txt
```

> TensorFlow is a large package. If installation is slow, be patient. On some machines, Python 3.12+ wheels may be unavailable; Python 3.10 or 3.11 is recommended for maximum ML package compatibility.

### 4.5 Environment variables

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set a strong `SECRET_KEY` for your machine.

### 4.6 Database setup

```powershell
python manage.py makemigrations
python manage.py migrate
```

### 4.7 Create an administrator (no hardcoded credentials)

```powershell
python manage.py createsuperuser
```

This interactively asks for username, email, and password. Staff/superuser accounts are auto-approved by the profile signal.

### 4.8 Dataset setup

A synthetic demo dataset is already included at `datasets/drugml_demo_dataset.csv`.

To regenerate it:

```powershell
python datasets\generate_demo_dataset.py
```

The dataset is clearly labeled as synthetic. For authentic data, obtain the source datasets through their official licenses and map them to the documented schema.

### 4.9 Train the models (choose one method)

**Option A — Web interface (recommended for demonstration):**

1. Start the server (next step).
2. Register a user, have an admin approve it, log in.
3. Go to **Model Training → Train Models**.
4. Training runs in a background thread; refresh to view progress/results.

**Option B — Command line:**

```powershell
python manage.py train_models
```

This trains all six models, saves artifacts to `trained_models/`, writes plots to `static/images/plots/`, and stores metrics in SQLite.

### 4.10 Run the Django server

```powershell
python manage.py runserver
```

Open your browser to:

- Landing page: <http://127.0.0.1:8000/>
- Django admin: <http://127.0.0.1:8000/admin/>
- Login: <http://127.0.0.1:8000/login/>
- Register: <http://127.0.0.1:8000/register/>

> In this environment port 8000 was occupied, so DrugML is run on port 8011 instead:
>
> ```powershell
> python manage.py runserver 127.0.0.1:8011
> ```
>
> The URLs above then become <http://127.0.0.1:8011/> (and `/admin/`, `/login/`, `/register/`). The desktop GUI's **Open Web UI** button uses this port.

### 4.11 Typical user flow

1. Register at `/register/` → status is **Pending**.
2. Administrator logs in at `/login/` (staff/superuser) → **Admin Panel → User Management** → Approve the user.
3. User logs in → dashboard unlocks.
4. Train models if not already trained.
5. Use **Drug Prediction** to generate a research Z-score.
6. Review, filter, export, or delete records in **Prediction History**.

---

## 5. Desktop GUI (Tkinter)

A native desktop interface is available at `desktop_gui.py`. It uses the **same** Django settings, SQLite database, trained model artifacts, preprocessing pipelines, and metadata as the web application — no separate data copy.

### 5.1 Run it

```powershell
python desktop_gui.py
```

To verify the UI builds correctly without leaving a window open:

```powershell
python desktop_gui.py --selftest
```

`SELFTEST_OK` confirms the interface initialized successfully.

### 5.2 Tabs

| Tab | What it does |
|---|---|
| **Prediction** | Enter the six features, choose a trained model, and get a Z-score with interpretation. Optionally save the result to SQLite for an approved Django username. |
| **Model Training** | Train all six models in a background thread with a live progress bar and log. |
| **Performance** | Table of R², MSE, MAE, RMSE, training time, and best-model flag; buttons to open the plots and models folders. |
| **History** | Browse, filter, export to CSV, and delete prediction records from the local SQLite database. |
| **About** | Quick start, feature summary, and data disclaimer. |

### 5.3 Notes

- The GUI's **Open Web UI** button points to <http://127.0.0.1:8011/> (the port DrugML uses in this environment). Update `WEB_URL` in `desktop_gui.py` if you run the Django server on a different port.
- Saving a prediction requires an existing Django user that is approved (or staff/superuser).
- Training overwrites existing artifacts in `trained_models/` and regenerates evaluation plots.
- All predictions are research estimates only — not clinically validated.

---

## 6. Machine Learning Details

### Primary features

1. `COSMIC_ID`
2. `ENCODED_DRUG_NAME`
3. `GENE_MUTATION_LEVEL`
4. `CNV`
5. `GENE_EXPRESSION`
6. `DRUG_GENE_INTERACTION_SCORE`

Target: `Z_SCORE`

### Preprocessing

- Missing value imputation (median for numeric, most-frequent for categorical)
- Duplicate removal
- IQR-based outlier capping for numeric features
- Ordinal encoding for `COSMIC_ID`
- Standard scaling for numeric features
- Drug-name encoding map saved in metadata and reused exactly at inference time
- 80/20 train-test split with fixed random seed

All learned preprocessing is fitted inside training pipelines on training data only to avoid data leakage.

### Models

| Model | Artifact |
|---|---|
| Random Forest | `trained_models/random_forest.joblib` |
| XGBoost | `trained_models/xgboost.joblib` |
| LightGBM | `trained_models/lightgbm.joblib` |
| CatBoost | `trained_models/catboost.joblib` |
| ANN | `trained_models/ann_preprocessor.joblib` + `trained_models/ann_model.keras` |
| Stacking Ensemble | `trained_models/stacking_ensemble.joblib` |

`trained_models/metadata.json` records the best model, feature schema, drug encoding map, dataset summary, split details, metrics, and plot paths.

### Z-score interpretation

| Z-score | Interpretation |
|---|---|
| `< 0` | Better-than-average drug response |
| `≈ 0` | Average drug response |
| `> 0` | Poorer-than-average drug response |

---

## 7. Security Notes

- Passwords are hashed with Django's password hashing system.
- CSRF protection is enabled for all forms.
- Session-based authentication is used.
- Registration forms validate duplicates and password strength using Django validators.
- Access control decorators protect dashboard, training, prediction, history, and admin views.
- Secret key is loaded from environment variables (`.env`).
- Model artifacts and metadata live outside static/media public serving paths.
- Error handling is implemented for missing datasets, missing models, invalid input, and training failures.

For production deployment, set `DEBUG=False`, configure `ALLOWED_HOSTS`, set a strong random `SECRET_KEY`, enable `SECURE_SSL_REDIRECT`, use HTTPS, and serve static files properly.

---

## 8. Sample Test Cases

Run:

```powershell
python manage.py test
```

Included tests cover:

- Registration creates a **Pending** profile
- Duplicate email prevention
- Weak password rejection
- Pending user cannot access the dashboard
- Approved user can access the dashboard
- Prediction history ownership and deletion protection
- Preprocessing pipeline produces the expected feature shape
- Z-score interpretation logic

---

## 9. Disclaimer

DrugML is an academic/demonstration research application. It does not provide medical advice. The synthetic dataset is not real biomedical data, and model predictions require experimental and clinical validation before any real-world use.
