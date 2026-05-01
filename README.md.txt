This project predicts the outcome of professional ATP tennis matches using historical data. It involves data exploration, advanced feature engineering, model training, and an interactive prediction script.

## Project Structure

*   **`1_data_exploration.ipynb`**: Cleans and processes raw ATP match data. Performs advanced feature engineering including:
    *   Shifted EWMA with Bayesian Shrinkage for player form and baseline stats.
    *   Pre-match Head-to-Head (H2H) win rates.
    *   Tennis-Abstract style dynamic K-factor Elo ratings (overall, surface-specific, and versus handedness).
    *   Recent short-term and long-term win rates.
    *   Data augmentation via the "Difference Approach" (Player 1 stats minus Player 2 stats).
    *   Generates references like `all_players.csv`.
*   **`2_model_training.ipynb`**: Trains and evaluates multiple supervised machine learning models: Logistic Regression, Random Forest Classifier, and a Tuned XGBoost Classifier. It scales features, evaluates accuracy, and checks feature importances.
*   **`predict_match.py`**: An interactive command-line Python script that simulates a realistic upcoming match. It takes two players and a surface, loads recent datasets to evaluate match conditions, automatically trains the XGBoost model, and predicts the win probability for Player 1.

## How to Run a Prediction

Execute the predictor script via your terminal:
```bash
python predict_match.py
```
You will be prompted to enter Player 1's ID, Player 2's ID, and the surface.

### Finding Player IDs
To make predictions using the `predict_match.py` script, you need specific player IDs. A complete, alphabetical mapping of player names to their respective player IDs can be found in `processed_data/all_players.csv`.

---

## Raw Data Features (Jeff Sackmann's ATP Match Data)

The raw CSV files from Jeff Sackmann's `tennis_atp` repository 

### Match & Tournament Information
*   **tourney_id**: Unique identifier of the tournament.
*   **tourney_name**: Name of the tournament (e.g., "Roland Garros").
*   **surface**: The court surface (Clay, Hard, Grass, Carpet).
*   **draw_size**: Number of entries in the tournament.
*   **tourney_level**: Category of tournament (G = Grand Slam, M = Masters 1000, A = ATP Tour, etc.).
*   **tourney_date**: Starting date of the tournament (Format: YYYYMMDD).
*   **match_num**: Match number within the tournament.
*   **score**: Final match score (e.g., 6-4 6-2).
*   **best_of**: Best of 3 or 5 sets.
*   **round**: Match stage (R128, R64, QF, SF, F, etc.).
*   **minutes**: Match duration in minutes.

### Player Metadata (Winner and Loser Columns)
*Note: These columns exist separately for both the winner (`winner_`) and loser (`loser_`).*
*   **winner_id / loser_id**: Unique player ID.
*   **winner_seed / loser_seed**: Tournament seeding (if applicable).
*   **winner_entry / loser_entry**: How the player entered the tournament (e.g., WC, Q, PR).
*   **winner_name / loser_name**: Player's full name.
*   **winner_hand / loser_hand**: Handedness (R = Right, L = Left, U = Unknown).
*   **winner_ht / loser_ht**: Height (in cm).
*   **winner_ioc / loser_ioc**: Country code.
*   **winner_age / loser_age**: Age at the time of the match.
*   **winner_rank / loser_rank**: Official ATP rank heading into the match.
*   **winner_rank_points / loser_rank_points**: Official ATP points heading into the match.

### Match Statistics (Winner and Loser Columns)
*Note: These columns exist separately for both the winner (`w_`) and loser (`l_`).*
*   **w_ace / l_ace**: Number of aces hit.
*   **w_df / l_df**: Number of double faults.
*   **w_svpt / l_svpt**: Total serve points played by the player.
*   **w_1stIn / l_1stIn**: Number of 1st serves made.
*   **w_1stWon / l_1stWon**: Number of 1st serve points won.
*   **w_2ndWon / l_2ndWon**: Number of 2nd serve points won.
*   **w_SvGms / l_SvGms**: Number of service games played.
*   **w_bpSaved / l_bpSaved**: Number of break points saved.
*   **w_bpFaced / l_bpFaced**: Total number of break points faced.

## Complete List of Raw Columns
The exact columns present in the raw data files are:

`tourney_id`, `tourney_name`, `surface`, `draw_size`, `tourney_level`, `tourney_date`, `match_num`, `winner_id`, `winner_seed`, `winner_entry`, `winner_name`, `winner_hand`, `winner_ht`, `winner_ioc`, `winner_age`, `loser_id`, `loser_seed`, `loser_entry`, `loser_name`, `loser_hand`, `loser_ht`, `loser_ioc`, `loser_age`, `score`, `best_of`, `round`, `minutes`, `w_ace`, `w_df`, `w_svpt`, `w_1stIn`, `w_1stWon`, `w_2ndWon`, `w_SvGms`, `w_bpSaved`, `w_bpFaced`, `l_ace`, `l_df`, `l_svpt`, `l_1stIn`, `l_1stWon`, `l_2ndWon`, `l_SvGms`, `l_bpSaved`, `l_bpFaced`, `winner_rank`, `winner_rank_points`, `loser_rank`, `loser_rank_points`