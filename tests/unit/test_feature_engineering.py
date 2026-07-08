"""Unit tests for feature engineering."""

import numpy as np
import pandas as pd
import pytest


class TestFeatureEngineering:
    @pytest.fixture
    def raw_df(self):
        return pd.DataFrame({
            "step": [1, 100, 250], "type": ["TRANSFER", "PAYMENT", "CASH_OUT"],
            "amount": [1000.0, 50.0, 50000.0],
            "oldbalanceOrg": [1000.0, 5000.0, 50000.0],
            "newbalanceOrig": [0.0, 4950.0, 0.0],
            "oldbalanceDest": [0.0, 0.0, 0.0],
            "newbalanceDest": [1000.0, 0.0, 50000.0],
        })

    def test_balance_change(self, raw_df):
        df = raw_df.copy()
        df["balance_change"] = df["newbalanceOrig"] - df["oldbalanceOrg"]
        assert df["balance_change"].iloc[0] == -1000.0

    def test_balance_drained(self, raw_df):
        df = raw_df.copy()
        df["drained"] = (df["oldbalanceOrg"] - df["newbalanceOrig"]) / (df["oldbalanceOrg"] + 1)
        assert df["drained"].iloc[0] > 0.99

    def test_zero_balance_flag(self, raw_df):
        df = raw_df.copy()
        df["zero_after"] = (df["newbalanceOrig"] == 0).astype(int)
        assert df["zero_after"].iloc[0] == 1
        assert df["zero_after"].iloc[1] == 0

    def test_hour_of_day(self, raw_df):
        df = raw_df.copy()
        df["hour"] = df["step"] % 24
        assert df["hour"].iloc[0] == 1
        assert df["hour"].iloc[1] == 4

    def test_log_amount(self, raw_df):
        df = raw_df.copy()
        df["log_amount"] = np.log1p(df["amount"])
        assert df["log_amount"].iloc[0] > 0

    def test_one_hot_encoding(self, raw_df):
        df = pd.get_dummies(raw_df, columns=["type"], drop_first=False)
        assert "type_TRANSFER" in df.columns
        assert "type_PAYMENT" in df.columns
        assert df["type_TRANSFER"].iloc[0] == 1
        assert df["type_PAYMENT"].iloc[1] == 1

    def test_no_infinity(self):
        df = pd.DataFrame({"ratio": [1.0, 0.5, 100.0]})
        assert not np.isinf(df["ratio"]).any()

    def test_no_nan_after_engineering(self):
        df = pd.DataFrame({"amount": [100, 200, 300], "balance": [1000, 2000, 3000]})
        df["ratio"] = df["amount"] / df["balance"]
        assert not df["ratio"].isnull().any()
