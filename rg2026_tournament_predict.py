import pandas as pd

from predict_match import load_state, predict_match, train_model
from rg2026_round1_predict import MATCHES, build_indices, resolve_player_id


def simulate_round(round_matches, model, feature_cols, state, round_label):
    results = []
    winners = []

    for match_idx, (p1_id, p1_name, p2_id, p2_name) in enumerate(round_matches, start=1):
        pred = predict_match(model, feature_cols, state, p1_id, p2_id, "Clay")
        if pred is None:
            continue

        p1_prob = float(pred[1])
        p2_prob = float(pred[0])
        if p1_prob >= p2_prob:
            winner_id, winner_name, winner_prob = p1_id, p1_name, p1_prob
        else:
            winner_id, winner_name, winner_prob = p2_id, p2_name, p2_prob

        results.append(
            {
                "round": round_label,
                "match_number": match_idx,
                "player1": p1_name,
                "player1_id": p1_id,
                "player2": p2_name,
                "player2_id": p2_id,
                "player1_win_prob": p1_prob,
                "player2_win_prob": p2_prob,
                "winner": winner_name,
                "winner_id": winner_id,
                "winner_prob": winner_prob,
            }
        )

        winners.append((winner_id, winner_name))

    return results, winners


def build_initial_round(players_df):
    name_to_rows, last_to_rows = build_indices(players_df)
    round_matches = []

    for p1_name, p2_name in MATCHES:
        p1_id, p1_full = resolve_player_id(p1_name, name_to_rows, last_to_rows)
        p2_id, p2_full = resolve_player_id(p2_name, name_to_rows, last_to_rows)

        if p1_id is None or p2_id is None:
            raise ValueError(f"Unresolved player in match: {p1_name} vs {p2_name}")

        round_matches.append((p1_id, p1_full, p2_id, p2_full))

    return round_matches


def main():
    players_df = pd.read_csv("processed_data/all_players.csv")
    round_matches = build_initial_round(players_df)

    print("Training model...")
    model, feature_cols = train_model()
    state = load_state()

    all_results = []

    round_labels = [
        "R1",
        "R2",
        "R3",
        "R4",
        "QF",
        "SF",
        "F",
    ]

    for round_label in round_labels:
        round_results, winners = simulate_round(
            round_matches, model, feature_cols, state, round_label
        )
        all_results.extend(round_results)

        if len(winners) == 1:
            break

        next_round = []
        for i in range(0, len(winners), 2):
            p1_id, p1_name = winners[i]
            p2_id, p2_name = winners[i + 1]
            next_round.append((p1_id, p1_name, p2_id, p2_name))

        round_matches = next_round

    output_path = "processed_data/rg2026_tournament_predictions.csv"
    pd.DataFrame(all_results).to_csv(output_path, index=False)
    print(f"Saved tournament predictions to {output_path}")


if __name__ == "__main__":
    main()
