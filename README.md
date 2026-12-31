# 🎾 ATP Match Outcome Predictor

> *"Rankings tell you where a player stood last Monday — Elo, surface form, and serve-return completeness tell you who wins today."* — A leakage-free machine learning pipeline that processes 27 years of ATP Tour match history, benchmarks 8 supervised model families, and simulates Grand Slam brackets.

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange?logo=xgboost)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Data-Pandas_&_NumPy-150458?logo=pandas)
![Dataset](https://img.shields.io/badge/ATP_Matches-2000--2026_(79k+)-2e8b57)

---

## 💡 Inspiration

Predicting professional tennis matches is deceptively hard. Official ATP rankings lag behind sudden breakthroughs, ignore surface specialization (Clay vs. Grass vs. Hard), and treat a gritty three-set win the same as a dominant straight-sets clinic.

We wanted to build a prediction engine that **models momentum and matchup dynamics the way an analyst would**: tracking dynamic Tennis-Abstract style Elo ratings across surfaces and opponent handedness, smoothing noisy serve/return percentages with Bayesian shrinkage, strictly eliminating future data leakage, and turning raw historical CSVs into an interactive matchup & tournament simulator.

---

## 🔍 What It Does

The pipeline transforms raw match logs from Jeff Sackmann's `tennis_atp` dataset (2000–2026) into pre-match predictions and full bracket simulations:

| Stage | What Happens |
|-------|-------------|
| 🧹 **Data Ingestion** | Combines **27 yearly ATP CSVs** (`2000–2026`, **79,172 matches**) sorted strictly chronologically by `tourney_date` and `match_num` |
| ⚙️ **Feature Engineering** | Builds **31 pre-match differential features**: dynamic Elo (overall, surface, vs. handedness), shifted EWMA serve/return stats, `completeness`, H2H rates, and rolling win windows |
| ⚖️ **Symmetric Augmentation** | Eliminates winner-column bias via the **Difference Approach** (`P1 - P2` and flipped `P2 - P1`), expanding 76,621 matches into **147,808 balanced rows** |
| 🤖 **Model Benchmarking** | Trains and tunes **8 model families** (Logistic Regression, Polynomial LR, KNN, MLP Neural Net, Decision Tree, Random Forest, Naive Bayes, XGBoost) using chronological splits |
| 🎯 **Interactive Match CLI** | Prompts for two ATP player IDs and a court surface (`Hard`, `Clay`, `Grass`), loads serialized player state (`export_state.pkl`), and outputs live win probabilities |
| 🏆 **Bracket Simulation** | Simulates a full 7-round **Roland Garros 2026** Clay draw (`R1` → `F`, 127 matches) and exports round-by-round predictions to CSV |

---

## 🏗️ How We Built It

### Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────┐
│               Raw ATP Match CSVs (2000–2026)                │
│         79,172 matches · 49 raw columns per match           │
└──────────────────────────────┬──────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────┐
│                1_data_exploration.ipynb                     │
│                                                             │
│  ┌──────────────────────┐   ┌────────────────────────────┐  │
│  │  Player Timeline     │   │  Stateful Chronological    │  │
│  │  (Shifted EWMA 5/30  │   │  Elo (Overall/Surf/Hand)   │  │
│  │  + Bayesian Shrink)  │   │  H2H · Rolling 10/50 Form  │  │
│  └──────────┬───────────┘   └─────────────┬──────────────┘  │
│             └──────────────┬──────────────┘                 │
│                            ▼                                │
│     Difference Augmentation (147,808 rows · 31 features)    │
│     Chronological Split: Train (131k) · Val (11.5k) · Test  │
└──────────────┬─────────────────────────────┬────────────────┘
               │ CSVs                        │ export_state.pkl
┌──────────────▼──────────────┐  ┌───────────▼────────────────┐
│   2_model_training.ipynb    │  │   Inference & Simulation   │
│                             │  │                            │
│  8 Classifiers · Predefined │  │  predict_match.py (CLI)    │
│  Split CV · Feature Impts   │  │  rg2026_tournament_predict │
│  & Confusion Matrix Plots   │  │  -> 127-match RG26 bracket │
└─────────────────────────────┘  └────────────────────────────┘
```

### Tech Stack

| Layer | Technology |
|-------|-----------|
| **Data Processing** | Python 3.12, Pandas, NumPy, `pickle`, `collections.deque` |
| **Machine Learning** | `scikit-learn` (LogisticRegression, PolynomialFeatures, KNeighborsClassifier, MLPClassifier, DecisionTreeClassifier, RandomForestClassifier, GaussianNB), `xgboost` (`XGBClassifier`) |
| **Validation & Tuning** | Chronological `PredefinedSplit`, `RandomizedSearchCV`, `GridSearchCV`, `StandardScaler` |
| **Visualization** | Matplotlib, Seaborn (accuracy comparisons, correlation heatmaps, feature importance, confusion matrix) |
| **Data Source** | Jeff Sackmann's `tennis_atp` repository (`raw_data/atp_matches_2000.csv` – `2026.csv`) |

### Engineered Features (31 Differentials)

Every model input is expressed strictly as `Player 1 - Player 2` using only information available **before** the match:

- **Player Metadata (4):** `diff_rank`, `diff_rank_points`, `diff_age`, `diff_ht`.
- **Tennis-Abstract Dynamic Elo (3):** `diff_elo`, `diff_surface_elo`, and `diff_hand_elo` initialized at `1500` with experience-scaled $K = \frac{250}{(N + 5)^{0.4}}$, giving newcomers fast convergence while stabilizing veterans.
- **Bayesian-Shrunk Head-to-Head (2):** `diff_h2h_win_pct` and `diff_h2h_surface_win_pct` shrunk toward a 50% prior ($C_{\text{h2h}} = 3$).
- **Rolling Win Rates (2):** `diff_recent_10_win_pct` (short-term hot streaks) and `diff_recent_50_win_pct` (long-term consistency) via `deque` with Bayesian shrinkage.
- **Shifted EWMA Form & Baseline (20):** 10 efficiency metrics (`1stIn_pct`, `1stWon_pct`, `2ndWon_pct`, `ace_pct`, `df_pct`, `bpSaved_pct`, `return_won_pct`, `bpConv_pct`, `serve_won_pct`, and `completeness = serve_won_pct × return_won_pct`) across `span = 5` (form) and `span = 30` (baseline), shifted via `.shift(1)` and blended with the global mean ($C = 10$).

### Key Design Decisions

- **Zero-Leakage Chronological Splits:** Standard random train/test or $k$-fold CV would leak future Elo and form into past matches. We split strictly by `tourney_date` — **Train** (`< 20230600`, 131,100 rows), **Validation** (`20230600–202505xx`, 11,530 rows), and **Test** (`>= 20250600`, 5,178 rows) — and pass a `PredefinedSplit` into all `GridSearchCV` / `RandomizedSearchCV` calls.
- **Symmetric Difference Augmentation:** Raw ATP files list every match as `(winner, loser)`. Duplicating each match in flipped `(loser, winner)` order creates an exact 50/50 target balance (`target_winner` $\in \{0, 1\}$) and forces models to learn symmetric player differentials.
- **Serialized Inference State (`export_state.pkl`):** Instead of recomputing 27 years of Elo and EWMA histories at prediction time, `1_data_exploration.ipynb` snapshots the latest per-player ratings, H2H dictionaries, rolling outcome queues, and EWMA profiles into `processed_data/export_state.pkl` for instant CLI inference.

---

## 📊 Model Benchmarks

Evaluated on the held-out chronological test set (**5,178 rows**, matches from June 2025 through May 2026):

| Model | Default Test Acc | Tuned Test Acc | Notable Config / Findings |
|-------|----------------:|---------------:|---------------------------|
| **Random Forest** | **0.6530** | — | `n_estimators=100` (strongest out-of-the-box ensemble) |
| **MLP Neural Net** | 0.6474 | **0.6524** | `(50, 50)` hidden layers, `tanh`, `alpha=0.01`, `lr=0.001` |
| **XGBoost** | 0.6445 | **0.6522** | `RandomizedSearchCV` (500 iters, 260s) reached `0.6522`; targeted `GridSearchCV` scored `0.6481` |
| **Gaussian Naive Bayes** | 0.6408 | 0.6450 | Tuned `var_smoothing=2.98e-9` |
| **Polynomial Logistic Reg.** | 0.6435 | 0.6445 | Degree-2 interaction-only features, `C=1` |
| **Logistic Regression** | 0.6439 | 0.6435 | Clean linear baseline (`C=0.1`) |
| **K-Nearest Neighbors** | 0.6037 | 0.6292 | Tuned to `n_neighbors=21`, Euclidean distance (`p=2`) |
| **Decision Tree** | 0.5630 | — | Overfits unpruned; highlights single-tree variance |

**Top Predictive Signals (Default XGBoost Feature Importance):**
1. `diff_elo` (`0.3600`) · 2. `diff_surface_elo` (`0.1423`) · 3. `diff_rank_points` (`0.0358`) · 4. `diff_rank` (`0.0299`) · 5. `diff_completeness_ewma_5` (`0.0232`)

---

## 🚧 Challenges & Engineering Lessons

- **Preventing Subtle Time Leakage:** Even a single unshifted rolling stat or global normalization before splitting inflates accuracy artificially. Ensuring `.shift(1)` on EWMAs, post-match updates for Elo/H2H/deques, and `StandardScaler` fit strictly on `X_train` kept evaluation honest.
- **Cold-Start & Sparse Player Noise:** Rookies with 1–2 tour matches can have extreme 100% or 0% stats. Applying Bayesian shrinkage ($C = 10$ for EWMAs, $C_{\text{h2h}} = 3$ for H2H, and prior weighting on rolling win rates) prevents small-sample outliers from distorting predictions.
- **Hyperparameter Search Compute Cost:** Exhaustive grid search over 8 XGBoost hyperparameters across 142k rows is prohibitive. Switching to a two-stage strategy — a 500-iteration `RandomizedSearchCV` (~4.3 min) followed by a narrowed `GridSearchCV` (~12.7 min) — made tuning tractable on local hardware.
- **Cross-Surface & Handedness Nuance:** Overall Elo alone misses clay specialists and lefty-matchup advantages. Splitting tracking dictionaries into `(player, surface)` and `(player, opponent_hand)` added strong signal without overfitting.

---

## 🏆 Accomplishments & Simulation Highlight

- **Leakage-free end-to-end ML workflow** spanning 27 years of ATP Tour data, from raw match logs to calibrated win probabilities.
- **Interpretable feature engineering**: `completeness` (`serve_won_pct × return_won_pct`) and dynamic surface/overall Elo consistently ranked among the top predictors across tree ensembles.
- **Roland Garros 2026 Full Bracket Simulation** (`processed_data/rg2026_tournament_predictions.csv`): Simulated all 127 matches from `R1` to `F` on Clay, projecting **Jannik Sinner** over **Alexander Zverev** in the final (**79.01%** win probability).

---

## 🚀 Quick Start

### 1. Environment Setup

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn jupyter
```

### 2. Run Interactive Match Prediction

```bash
python predict_match.py
```

You will be prompted to enter:
- **Player 1 ID** (e.g., `206173` for Jannik Sinner)
- **Player 2 ID** (e.g., `100644` for Alexander Zverev)
- **Surface** (`Hard`, `Clay`, or `Grass`)

> 💡 **Finding Player IDs:** Look up any of the **2,792** tracked players alphabetically in [`processed_data/all_players.csv`](processed_data/all_players.csv).

### 3. Rebuild Features or Re-train Models (Optional)

Run the notebooks in order if you add new yearly CSVs to `raw_data/`:
1. [`1_data_exploration.ipynb`](1_data_exploration.ipynb) — generates `train.csv`, `val.csv`, `test.csv`, `all_players.csv`, and `export_state.pkl`.
2. [`2_model_training.ipynb`](2_model_training.ipynb) — trains, tunes, and visualizes all 8 model families.

> 📝 Note: [`rg2026_tournament_predict.py`](rg2026_tournament_predict.py) simulates the 7-round bracket and writes [`processed_data/rg2026_tournament_predictions.csv`](processed_data/rg2026_tournament_predictions.csv); it expects a `rg2026_round1_predict` module providing `MATCHES`, `build_indices`, and `resolve_player_id`.

---

## 📁 Project Structure

```
├── 1_data_exploration.ipynb        # Ingestion, Elo/EWMA/H2H engineering, augmentation & state export
├── 2_model_training.ipynb          # 8-model benchmark, chronological CV tuning & visualizations
├── predict_match.py                # Interactive CLI match-outcome predictor (XGBoost)
├── rg2026_tournament_predict.py    # 7-round Roland Garros 2026 bracket simulator
├── Roland_Garros_Draws.pdf         # Official draw reference used for RG 2026 simulation
├── raw_data/
│   └── atp_matches_2000..2026.csv  # 27 yearly ATP match logs from Jeff Sackmann's tennis_atp
└── processed_data/
    ├── train.csv                   # 131,100 chronological training rows (< 2023-06)
    ├── val.csv                     # 11,530 validation rows (2023-06 to 2025-05)
    ├── test.csv                    # 5,178 test rows (>= 2025-06)
    ├── all_players.csv             # 2,792 player ID <-> name mappings
    ├── export_state.pkl            # Serialized Elo, H2H, rolling outcomes & EWMA snapshots
    └── rg2026_tournament_predictions.csv  # Simulated 127-match Roland Garros 2026 results
```

---

## 📖 Raw Data Schema Reference

<details>
<summary><strong>Click to expand all 49 raw columns from Jeff Sackmann's <code>tennis_atp</code> CSVs</strong></summary>

### Match & Tournament Information
- `tourney_id` — Unique tournament identifier.
- `tourney_name` — Tournament name (e.g., `"Roland Garros"`).
- `surface` — Court surface (`Clay`, `Hard`, `Grass`, `Carpet`).
- `draw_size` — Number of entries in the draw.
- `tourney_level` — Category (`G` = Grand Slam, `M` = Masters 1000, `A` = ATP Tour, `D` = Davis Cup, etc.).
- `tourney_date` — Tournament start date (`YYYYMMDD`).
- `match_num` — Match number within the tournament.
- `score` — Final match score (e.g., `6-4 6-2`).
- `best_of` — Best of `3` or `5` sets.
- `round` — Match stage (`R128`, `R64`, `R32`, `R16`, `QF`, `SF`, `F`, `RR`, etc.).
- `minutes` — Match duration in minutes.

### Player Metadata (`winner_` and `loser_` prefixes)
- `winner_id` / `loser_id` — Unique ATP player ID.
- `winner_seed` / `loser_seed` — Tournament seeding.
- `winner_entry` / `loser_entry` — Entry type (`WC`, `Q`, `PR`, `LL`, etc.).
- `winner_name` / `loser_name` — Player's full name.
- `winner_hand` / `loser_hand` — Handedness (`R` = Right, `L` = Left, `U` = Unknown).
- `winner_ht` / `loser_ht` — Height in cm.
- `winner_ioc` / `loser_ioc` — 3-letter country code.
- `winner_age` / `loser_age` — Player age at match time.
- `winner_rank` / `loser_rank` — Official ATP ranking entering the match.
- `winner_rank_points` / `loser_rank_points` — Official ATP ranking points entering the match.

### Match Statistics (`w_` and `l_` prefixes)
- `w_ace` / `l_ace` — Aces hit.
- `w_df` / `l_df` — Double faults.
- `w_svpt` / `l_svpt` — Total serve points played.
- `w_1stIn` / `l_1stIn` — First serves made.
- `w_1stWon` / `l_1stWon` — First-serve points won.
- `w_2ndWon` / `l_2ndWon` — Second-serve points won.
- `w_SvGms` / `l_SvGms` — Service games played.
- `w_bpSaved` / `l_bpSaved` — Break points saved.
- `w_bpFaced` / `l_bpFaced` — Total break points faced.

</details>
