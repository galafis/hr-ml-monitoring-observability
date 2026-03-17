"""Tests for the model trainer."""

from __future__ import annotations

import tempfile

import numpy as np
import pandas as pd

from src.data.model_trainer import TurnoverModelTrainer


class TestTurnoverModelTrainer:
    """Tests for TurnoverModelTrainer."""

    def test_train_returns_metrics(
        self, trainer: TurnoverModelTrainer,
    ) -> None:
        # trainer is already trained via fixture
        assert trainer.pipeline is not None

    def test_reference_stats_exist(
        self, trainer: TurnoverModelTrainer,
    ) -> None:
        stats = trainer.reference_stats
        assert "numeric" in stats
        assert "categorical" in stats
        assert "target_rate" in stats
        assert stats["n_rows"] > 0

    def test_predict_returns_probabilities(
        self,
        trainer: TurnoverModelTrainer,
        training_df: pd.DataFrame,
    ) -> None:
        preds = trainer.predict(training_df.head(10))
        assert isinstance(preds, np.ndarray)
        assert len(preds) == 10
        assert all(0 <= p <= 1 for p in preds)

    def test_save_and_load(
        self,
        trainer: TurnoverModelTrainer,
        training_df: pd.DataFrame,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trainer.save(tmp)
            loaded = TurnoverModelTrainer.load(tmp)
            preds_orig = trainer.predict(training_df.head(5))
            preds_loaded = loaded.predict(training_df.head(5))
            np.testing.assert_array_almost_equal(preds_orig, preds_loaded)

    def test_reference_stats_numeric_keys(
        self, trainer: TurnoverModelTrainer,
    ) -> None:
        stats = trainer.reference_stats
        assert "age" in stats["numeric"]
        assert "mean" in stats["numeric"]["age"]
        assert "std" in stats["numeric"]["age"]

    def test_reference_stats_categorical_keys(
        self, trainer: TurnoverModelTrainer,
    ) -> None:
        stats = trainer.reference_stats
        assert "department" in stats["categorical"]
        assert isinstance(stats["categorical"]["department"], dict)
