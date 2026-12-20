# Hotel ML Project - CRISP-DM + Revenue Management Lab

[![CI/CD](https://github.com/hieungovt/hotel_demand_ml/actions/workflows/ci.yml/badge.svg)](https://github.com/hieungovt/hotel_demand_ml/actions/workflows/ci.yml)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Production-ready ML system for hotel booking cancellation prediction and demand forecasting.**

Built following the CRISP-DM methodology with FastAPI, Docker, and CI/CD.

---

## 🎯 Features

- **Cancellation Prediction**: XGBoost classifier predicts booking cancellation probability
- **Demand Forecasting**: Prophet time series model forecasts future bookings
- **REST API**: FastAPI with automatic OpenAPI documentation
- **Containerized**: Docker support for easy deployment
- **CI/CD**: GitHub Actions for automated testing and deployment
- **Cloud Ready**: One-click deploy to Render (free tier)
- **Revenue Management Lab**: panel data, IV/2SLS, SciPy, difference-in-differences,
  matching, uplift modelling, mixed-integer programming and dynamic programming
  (see [below](#-revenue-management-lab))

---

## 🚀 Quick Start

### Local Development

```bash
# Clone the repository
git clone https://github.com/hieungovt/hotel_demand_ml.git
cd hotel_demand_ml

# Create conda environment
conda env create -f environment.yml
conda activate hotel_ml

# Or use pip
pip install -r requirements.txt

# Run the API
cd api
uvicorn main:app --reload
```

### Docker

```bash
# Build and run
docker-compose up --build

# Or build manually
docker build -t hotel-ml-api .
docker run -p 8000:8000 hotel-ml-api
```

---

## 📁 Project Structure

```
hotel_demand_ml/
├── api/                    # FastAPI application
│   └── main.py             # API endpoints
├── data/
│   ├── raw/                # Original dataset
│   └── processed/          # Cleaned data
├── models/                 # Trained ML models
│   ├── cancellation_model.pkl
│   └── demand_model.pkl
├── notebooks/              # Jupyter notebooks (CRISP-DM)
│   ├── 01_eda.ipynb        # Exploratory Data Analysis
│   ├── 02_classification.ipynb  # Cancellation model
│   ├── 03_time_series.ipynb     # Demand forecasting
│   └── 04_revenue_lab.ipynb     # Revenue management lab
├── reports/                # Revenue lab results, figures, tables, report
├── scripts/run_lab.py      # Runs the revenue lab end to end
├── src/                    # Source code
│   ├── revlab/             # Revenue Management Lab package
│   ├── preprocessing.py
│   ├── classification_model.py
│   └── time_series_model.py
├── tests/                  # Pytest tests
├── .github/workflows/      # CI/CD pipeline
├── Dockerfile
├── docker-compose.yml
├── render.yaml             # Render deployment config
└── requirements.txt
```

---

## 📈 Revenue Management Lab

`src/revlab/` extends the project from prediction to pricing and capacity decisions.
Run everything with:

```bash
python scripts/run_lab.py          # ~3 minutes; writes reports/
python scripts/run_lab.py --quick  # fewer simulation / bootstrap draws
```

Outputs: [`reports/REVENUE_LAB_REPORT.md`](reports/REVENUE_LAB_REPORT.md) (every number
comes from `reports/results.json`), `reports/figures/`, `reports/tables/`, and the walkthrough
notebook [`notebooks/04_revenue_lab.ipynb`](notebooks/04_revenue_lab.ipynb).

| Module | What it does |
|---|---|
| `data.py` | Weekly panel: hotel × room type × market segment × arrival week (114 weeks); leave-one-out price instruments; optional Snowflake loader (env-gated, never required) |
| `panel.py` | Pooled OLS, entity/two-way fixed effects (clustered), random effects (`linearmodels`) and a Hausman test |
| `iv.py` | 2SLS price elasticity using the same room's price in other segments / channels that week; first-stage F, Kleibergen-Paap F vs Stock-Yogo, Sargan / Wooldridge overid, Durbin-Wu-Hausman |
| `demand.py` | `scipy.optimize.curve_fit` demand curves, `minimize` / `minimize_scalar` revenue-optimal prices (with capacity), `scipy.stats` Poisson vs negative-binomial arrival rates with GOF tests |
| `did.py` | Lisbon (tourist tax, 2016-01-01) vs Algarve weekly DiD, event study, placebo test and randomization inference, since two hotels make clustered SEs unreliable |
| `matching.py` | Propensity-score matching (caliper, common support), SMD balance, bootstrap CI, IPW, Rosenbaum bounds for the Non Refund cancellation puzzle |
| `uplift.py` | T-learner, X-learner and class-transformation uplift models for a deposit policy; Qini curves and AUQC with propensity weighting |
| `mip.py` | Price-level and room-allocation MIP (upgrades, price ladder) built once in matrix form and solved with HiGHS and Gurobi (size-limited pip license; skipped gracefully if unavailable) |
| `dp.py` | Bellman capacity-control DP vs EMSR-b (static and re-optimized) vs FCFS, 10k-path Monte Carlo with common random numbers and bootstrap RevPAR-lift CIs |

### Headline results (from the latest run)

| Area | Question | Result |
|---|---|---|
| Panel data | Hausman test (FE vs RE) | chi2(8) = 92.9, p < 0.001 -> fixed effects |
| IV / 2SLS | Elasticity, entity + week FE | OLS 0.42 vs 2SLS 0.75, first-stage KP F = 109 (strong but invalid: common room-week demand shocks) |
| IV / 2SLS | Elasticity, hotel x week FE | 2SLS 1.36 (SE 3.43), KP F = 0.48 -> weak instruments |
| DiD | Lisbon tax: log bookings / log ADR | +0.337 (RI p = 0.10) / +0.162 (RI p = 0.06); not significant |
| Matching | Non Refund -> cancellation | naive 71.0 pts -> matched ATT 36.2 pts [35.5, 37.1], IPW 28.0 pts |
| Uplift | Best AUQC (IPW Qini) | class_transformation: 0.0176 vs random -0.0002 |
| MIP | HiGHS vs Gurobi (900 vars, 360 binary) | 2,368,291 vs 2,368,291 (rel. diff 1e-13) |
| DP | RevPAR lift vs EMSR-b (Lisbon) | +0.34% [95% CI 0.33, 0.36]; tight capacity +0.64% (DP vs FCFS +9.15%) |

The report covers the negative findings in full. The Hausman-style instruments are strong but
not valid, so the data does not identify a credible demand elasticity, and the
optimization modules use assumed elasticities with a sensitivity analysis. The tax DiD has
little power. The Non Refund effect is mostly selection from group and tour-operator blocks.

### Revenue Lab API

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/revlab/optimal-price` | Revenue/profit-maximizing price for a constant-elasticity demand curve, with optional capacity |
| POST | `/revlab/booking-control` | DP accept/reject decision and bid price for a request (remaining rooms, periods left, fare class) |
| GET | `/revlab/results` | Latest lab results (`reports/results.json`) |

```bash
curl -X POST localhost:8000/revlab/booking-control -H "Content-Type: application/json" \
  -d '{"remaining_capacity": 20, "periods_remaining": 50, "fare_class": 3}'
```

These endpoints do not need trained model files. The Streamlit dashboard has a
**Revenue Lab** page.

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check & model status |
| POST | `/predict/cancellation` | Predict single booking cancellation |
| POST | `/predict/cancellation/batch` | Batch cancellation predictions |
| GET | `/predict/demand?days=30` | Forecast demand for N days |

### Example: Cancellation Prediction

```bash
curl -X POST "http://localhost:8000/predict/cancellation" \
  -H "Content-Type: application/json" \
  -d '{
    "lead_time": 45,
    "arrival_date_week_number": 27,
    "arrival_month_num": 7,
    "stays_in_weekend_nights": 2,
    "stays_in_week_nights": 5,
    "adults": 2,
    "children": 1,
    "babies": 0,
    "adr": 120.50,
    "hotel": 1,
    "meal": 1,
    "market_segment": 2,
    "distribution_channel": 1,
    "deposit_type": 0,
    "customer_type": 1,
    "season": 2
  }'
```

Response:
```json
{
  "will_cancel": false,
  "cancellation_probability": 0.23,
  "confidence": "high"
}
```

### Interactive Docs

Once running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

---

## ☁️ Deploy to Render (Free Tier)

### Option 1: One-Click Deploy

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/hieungovt/hotel_demand_ml)

### Option 2: Manual Setup

1. **Push to GitHub**
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   git remote add origin https://github.com/hieungovt/hotel_demand_ml.git
   git push -u origin main
   ```

2. **Create Render Account**
   - Go to [render.com](https://render.com) and sign up (free)

3. **Create New Web Service**
   - Click "New" → "Web Service"
   - Connect your GitHub repository
   - Select "Docker" as environment
   - Choose "Free" plan
   - Click "Create Web Service"

4. **Set Environment Variables** (in Render dashboard)
   - `PORT`: `8000`

5. **Your API will be live at**:
   `https://hotel-ml-api.onrender.com`

### Auto-Deploy with GitHub Actions

Add your Render deploy hook as a GitHub secret:
1. In Render dashboard → Your Service → Settings → Deploy Hook
2. In GitHub → Settings → Secrets → Add `RENDER_DEPLOY_HOOK`

---

## 🧪 Testing

```bash
# Install test dependencies
pip install pytest pytest-cov httpx

# Run tests
pytest tests/ -v

# With coverage
pytest tests/ -v --cov=src --cov=api
```

---

## 📊 Model Performance

| Model | Metric | Score |
|-------|--------|-------|
| Cancellation Classifier | ROC-AUC | ~0.85 |
| Cancellation Classifier | F1-Score | ~0.78 |
| Demand Forecaster | MAPE | ~15% |

---

## 🛠️ Tech Stack

- **ML**: XGBoost, Prophet, scikit-learn
- **Econometrics / causal**: linearmodels, statsmodels, SciPy
- **Optimization**: HiGHS (scipy.optimize.milp / highspy), Gurobi (gurobipy)
- **API**: FastAPI, Pydantic, Uvicorn
- **Data**: Pandas, NumPy
- **Containerization**: Docker, Docker Compose
- **CI/CD**: GitHub Actions
- **Cloud**: Render (free tier)

---

## 👤 Author

**hieungovt**: [github.com/hieungovt](https://github.com/hieungovt)

---

## 📝 License

MIT License - feel free to use this project for learning or as a template.

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request
