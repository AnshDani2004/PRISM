#!/usr/bin/env python3
"""Phase 2 validation checkpoint."""
import numpy as np
from src.data.database import PrismDatabase
from src.models.bradley_terry import BradleyTerryModel
from src.models.inplay_xgb import XGBInPlayModel
from src.models.margin_model import MarginRatingModel


def main() -> None:
    db = PrismDatabase()
    all_states = db.query_df("SELECT * FROM game_states")
    if all_states.empty:
        raise SystemExit("No game_states in database. Run ingest_sports.py first.")

    # Train on 2018-2022, test on 2023 (held-out test set)
    train = all_states[all_states["season"] <= 2022].copy()
    test = all_states[all_states["season"] == 2023].copy()

    train_final = BradleyTerryModel.final_game_states(train)
    test_final = BradleyTerryModel.final_game_states(test)
    train_outcomes = BradleyTerryModel.home_win_outcomes(train_final)
    test_outcomes = BradleyTerryModel.home_win_outcomes(test_final).to_numpy()

    print(f"Train games: {len(train_final)}, Test games: {len(test_final)}")

    # Bradley-Terry (pre-game)
    print("Fitting Bradley-Terry...")
    bt = BradleyTerryModel().fit(train, train_outcomes)
    bt_probs = bt.predict(test_final)
    bt_ece = bt.calibration_error(bt_probs, test_outcomes)
    bt_brier = float(np.mean((bt_probs - test_outcomes) ** 2))
    print(f"bradley_terry: ECE={bt_ece:.4f}, Brier={bt_brier:.4f}")

    # Margin model (pre-game)
    print("Fitting MarginRatingModel...")
    mm = MarginRatingModel().fit(train, train_outcomes)
    mm_probs = mm.predict(test_final)
    mm_ece = mm.calibration_error(mm_probs, test_outcomes)
    mm_brier = float(np.mean((mm_probs - test_outcomes) ** 2))
    print(f"margin_model: ECE={mm_ece:.4f}, Brier={mm_brier:.4f}")

    # XGBoost in-play (NFL only to keep runtime reasonable)
    print("Fitting XGBInPlayModel (NFL only)...")
    nfl_train = train[train["sport"] == "NFL"].copy()
    nfl_test = test[test["sport"] == "NFL"].copy()
    nfl_train_final = BradleyTerryModel.final_game_states(nfl_train)
    nfl_test_final = BradleyTerryModel.final_game_states(nfl_test)
    nfl_train_outcomes = BradleyTerryModel.home_win_outcomes(nfl_train_final)
    nfl_test_outcomes = BradleyTerryModel.home_win_outcomes(nfl_test_final).to_numpy()
    xgb = XGBInPlayModel().fit(nfl_train, nfl_train_outcomes)
    xgb_probs = xgb.predict(nfl_test)
    nfl_test_outcomes_repeated = BradleyTerryModel.home_win_outcomes(
        BradleyTerryModel.final_game_states(nfl_test)
    ).to_numpy()
    # Align outcomes to in-play states
    game_outcome_map = dict(zip(nfl_test_final["game_id"], nfl_test_outcomes))
    aligned_outcomes = np.array([
        game_outcome_map.get(gid, 0.5)
        for gid in nfl_test["game_id"]
    ])
    xgb_ece = xgb.calibration_error(xgb_probs, aligned_outcomes)
    xgb_brier = float(np.mean((xgb_probs - aligned_outcomes) ** 2))
    print(f"xgb_inplay (NFL): ECE={xgb_ece:.4f}, Brier={xgb_brier:.4f}")

    # Validation checks
    for name, probs, outcomes in [
        ("bradley_terry", bt_probs, test_outcomes),
        ("margin_model", mm_probs, test_outcomes),
        ("xgb_inplay", xgb_probs, aligned_outcomes),
    ]:
        assert np.all(probs >= 0) and np.all(probs <= 1), f"{name}: probs out of range"
        assert not np.any(np.isnan(probs)), f"{name}: NaN predictions"
        ece = float(np.mean(np.abs(probs - outcomes)))
        assert ece < 0.35, f"{name}: ECE {ece:.3f} too high"

    print("\nPhase 2 checkpoint PASSED")


if __name__ == "__main__":
    main()
