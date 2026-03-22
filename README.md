# Future Regret Simulator v3
## Setup & Run (3 steps, ~2 minutes)

### 1. Install Python dependencies
```bash
pip install numpy scikit-learn xgboost flask flask-cors
```

### 2. Start the ML server
```bash
python3 server.py
```
You'll see:
```
Generating synthetic behavioral training data (n=2000)...
Training wellbeing model (XGBRegressor)...
Training energy model (XGBRegressor)...
Training focus model (XGBRegressor)...
Training regret classifier (XGBClassifier)...
Training 30-day trajectory model (GradientBoosting)...
All models trained ✓
Running at http://localhost:5000
```

### 3. Open the app
Open `index.html` in your browser. That's it.

---

## File Overview

| File | Purpose |
|------|---------|
| `ml_engine.py` | XGBoost + GradientBoosting models, 9-feature habit vectors, 30-day compounding |
| `server.py` | Flask API — `/habits` and `/simulate` endpoints + narrative bank |
| `index.html` | 5-screen RPG game UI |
| `style.css` | CRT terminal / pixel game aesthetic |
| `app.js` | Frontend logic + Canvas trajectory chart |

---

## ML Architecture

**5 trained models:**
- XGBRegressor → wellbeing score
- XGBRegressor → energy score
- XGBRegressor → focus score
- XGBClassifier → regret probability
- GradientBoostingRegressor → 30-day trajectory

**9 neuropsychological features per habit:**
dopamine_impact, cortisol_impact, prefrontal_load, bdnf_effect,
discipline_signal, social_connection, physical_health, sleep_quality_effect, compounding_rate

**Research basis:**
- LASSO-based habit prediction (Buyalskaya et al., PNAS 2023)
- XGBoost for behavioral outcomes (Zhai et al., J. Counseling & Development 2024)
- Dopamine/cortisol compounding (Huberman Lab, neuroscience review)
- Sleep as dominant predictor, AUC=0.87 (Frontiers Psychiatry 2025)
