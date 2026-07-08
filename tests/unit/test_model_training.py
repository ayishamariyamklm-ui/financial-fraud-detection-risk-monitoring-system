"""Unit tests for model training."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


class TestModelTraining:
    @pytest.fixture
    def sample_data(self):
        np.random.seed(42)
        X = pd.DataFrame(np.random.rand(100, 5), columns=[f"f{i}" for i in range(5)])
        y = np.random.binomial(1, 0.1, 100)
        return X, y

    def test_random_forest(self, sample_data):
        X, y = sample_data
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X, y)
        assert hasattr(model, "predict")
        assert hasattr(model, "predict_proba")
        assert len(model.predict(X)) == len(X)

    def test_logistic_regression(self, sample_data):
        X, y = sample_data
        model = LogisticRegression(max_iter=100, random_state=42)
        model.fit(X, y)
        assert hasattr(model, "coef_")
        assert len(model.predict(X)) == len(X)

    def test_predict_proba_valid(self, sample_data):
        X, y = sample_data
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X, y)
        probs = model.predict_proba(X)
        assert probs.shape == (len(X), 2)
        assert (probs >= 0).all() and (probs <= 1).all()
        assert np.allclose(probs.sum(axis=1), 1.0)

    def test_smote(self):
        from imblearn.over_sampling import SMOTE
        np.random.seed(42)
        X = np.random.rand(100, 5)
        y = np.array([0] * 95 + [1] * 5)
        _, y_res, *_ = SMOTE(random_state=42, k_neighbors=3).fit_resample(X, y)
        assert np.sum(y_res == 1) == np.sum(y_res == 0)

    def test_roc_auc(self):
        y_true = [0, 0, 1, 1, 0, 1, 0]
        y_prob = [0.1, 0.2, 0.9, 0.8, 0.3, 0.7, 0.4]
        auc = roc_auc_score(y_true, y_prob)
        assert 0 <= auc <= 1
        assert auc > 0.5
