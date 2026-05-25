import os
import pickle

import pandas as pd
import numpy as np
from xgboost import XGBClassifier

def train_model():
    # Load the ready-to-use data
    train_df = pd.read_csv('processed_data/train.csv')
    val_df = pd.read_csv('processed_data/val.csv')

    features_to_drop = ['tourney_date', 'p1_id', 'p2_id', 'target_winner', 'tourney_level', 'surface']

    X_train = train_df.drop(columns=features_to_drop)
    y_train = train_df['target_winner']

    # Initialize the Tuned XGBoost Classifier
    xgb_clf_tuned = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        min_child_weight=10,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42, 
        n_jobs=-1, 
        eval_metric='logloss'
    )

    # Train the tuned model
    xgb_clf_tuned.fit(X_train, y_train)
    return xgb_clf_tuned, X_train.columns

def load_state(state_file='processed_data/export_state.pkl'):
    if not os.path.exists(state_file):
        raise FileNotFoundError(
            f"Tracking state file '{state_file}' not found. Please run 1_data_exploration.ipynb completely first to generate it."
        )

    with open(state_file, 'rb') as f:
        return pickle.load(f)


def _default_profile(ewma_columns):
    profile = {
        'rank': 0,
        'rank_points': 0,
        'age': 0,
        'ht': 0,
        'hand': 'U',
    }

    for col in ewma_columns:
        profile[col] = 0

    return profile


def _build_feature_row(p1_id, p2_id, surface, state):
    profiles = state['player_profiles']
    elo_ratings = state['elo_ratings']
    surface_elo_ratings = state['surface_elo_ratings']
    hand_elo_ratings = state['hand_elo_ratings']
    h2h_records = state['h2h_records']
    h2h_surf_records = state['h2h_surf_records']
    recent_outcomes = state['recent_outcomes']
    ewma_columns = state['ewma_columns']

    p1_prof = profiles.get(p1_id) or _default_profile(ewma_columns)
    p2_prof = profiles.get(p2_id) or _default_profile(ewma_columns)
    
    p1_hand = p1_prof.get('hand', 'U') if pd.notna(p1_prof.get('hand')) else 'U'
    p2_hand = p2_prof.get('hand', 'U') if pd.notna(p2_prof.get('hand')) else 'U'
    
    # Compute Head-to-Head Win Pcts
    pair = tuple(sorted((p1_id, p2_id)))
    # pair_surf in training matched the exact match surface
    pair_surf = (pair, surface)
    C_h2h = 3
    
    if pair in h2h_records:
        p1_wins = h2h_records[pair].get(p1_id, 0)
        p2_wins = h2h_records[pair].get(p2_id, 0)
    else:
        p1_wins, p2_wins = 0, 0
    
    # The rate is shrunk towards 50/50 using C_h2h weight
    p1_h2h_win_pct = (p1_wins + C_h2h * 0.5) / (p1_wins + p2_wins + C_h2h)
    p2_h2h_win_pct = (p2_wins + C_h2h * 0.5) / (p1_wins + p2_wins + C_h2h)
    
    if pair_surf in h2h_surf_records:
        p1_wins_surf = h2h_surf_records[pair_surf].get(p1_id, 0)
        p2_wins_surf = h2h_surf_records[pair_surf].get(p2_id, 0)
    else:
        p1_wins_surf, p2_wins_surf = 0, 0
        
    p1_h2h_surf_win_pct = (p1_wins_surf + C_h2h * 0.5) / (p1_wins_surf + p2_wins_surf + C_h2h)
    p2_h2h_surf_win_pct = (p2_wins_surf + C_h2h * 0.5) / (p1_wins_surf + p2_wins_surf + C_h2h)
    
    # Elos
    INITIAL_ELO = 1500
    p1_elo = elo_ratings.get(p1_id, INITIAL_ELO)
    p2_elo = elo_ratings.get(p2_id, INITIAL_ELO)
    
    p1_surf_elo = surface_elo_ratings.get((p1_id, surface), INITIAL_ELO)
    p2_surf_elo = surface_elo_ratings.get((p2_id, surface), INITIAL_ELO)
    
    p1_hand_elo = hand_elo_ratings.get((p1_id, p2_hand), INITIAL_ELO)
    p2_hand_elo = hand_elo_ratings.get((p2_id, p1_hand), INITIAL_ELO)
    
    # Recent Form
    def get_shrunk_win_rate(outcomes, k):
        PRIOR_WEIGHT = 3
        relevant = outcomes[-k:] if len(outcomes) > 0 else []
        wins = sum(relevant)
        return (wins + PRIOR_WEIGHT * 0.5) / (len(relevant) + PRIOR_WEIGHT)

    p1_recent = recent_outcomes.get(p1_id, [])
    p2_recent = recent_outcomes.get(p2_id, [])
    
    p1_recent_10 = get_shrunk_win_rate(p1_recent, 10)
    p2_recent_10 = get_shrunk_win_rate(p2_recent, 10)
    p1_recent_50 = get_shrunk_win_rate(p1_recent, 50)
    p2_recent_50 = get_shrunk_win_rate(p2_recent, 50)
    
    # Assemble final diff record strictly referencing what the model expects
    row = {}
    
    def get_diff(v1, v2):
        if pd.isna(v1) or pd.isna(v2):
            return 0.0
        return float(v1) - float(v2)

    row['diff_rank'] = get_diff(p1_prof.get('rank', 0), p2_prof.get('rank', 0))
    row['diff_rank_points'] = get_diff(p1_prof.get('rank_points', 0), p2_prof.get('rank_points', 0))
    row['diff_age'] = get_diff(p1_prof.get('age', 0), p2_prof.get('age', 0))
    row['diff_ht'] = get_diff(p1_prof.get('ht', 0), p2_prof.get('ht', 0))
    
    row['diff_h2h_win_pct'] = p1_h2h_win_pct - p2_h2h_win_pct
    row['diff_h2h_surface_win_pct'] = p1_h2h_surf_win_pct - p2_h2h_surf_win_pct
    
    row['diff_elo'] = p1_elo - p2_elo
    row['diff_surface_elo'] = p1_surf_elo - p2_surf_elo
    row['diff_hand_elo'] = p1_hand_elo - p2_hand_elo
    
    row['diff_recent_10_win_pct'] = p1_recent_10 - p2_recent_10
    row['diff_recent_50_win_pct'] = p1_recent_50 - p2_recent_50
    
    for col in ewma_columns:
        row[f'diff_{col}'] = get_diff(p1_prof.get(col, 0), p2_prof.get(col, 0))

    return row


def predict_match(model, feature_cols, state, p1_id, p2_id, surface):
    row = _build_feature_row(p1_id, p2_id, surface, state)
    if row is None:
        return None

    features = pd.DataFrame([row])[feature_cols]
    return model.predict_proba(features)[0]


def predict_winner(p1_id, p2_id, surface):
    print("Training model...")
    model, feature_cols = train_model()

    try:
        state = load_state()
    except FileNotFoundError as exc:
        print(str(exc))
        return

    pred = predict_match(model, feature_cols, state, p1_id, p2_id, surface)
    if pred is None:
        print("One or both players not found in historical data.")
        return

    print(f"\nPrediction for Match: {p1_id} vs {p2_id} on {surface}")
    print(f"Probability of Player {p1_id} winning: {pred[1]*100:.2f}%")
    print(f"Probability of Player {p2_id} winning: {pred[0]*100:.2f}%")

if __name__ == '__main__':
    p1 = int(input("Enter Player 1 ID: "))
    p2 = int(input("Enter Player 2 ID: "))
    surf = input("Enter Surface (Hard, Clay, Grass): ")
    while surf not in ['Hard', 'Clay', 'Grass']:
        surf = input("Invalid surface. Please enter Hard, Clay, or Grass: ")
    predict_winner(p1, p2, surf)
