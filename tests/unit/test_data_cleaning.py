"""Unit tests for data cleaning."""

import numpy as np
import pandas as pd
import pytest


class TestDataCleaning:
    @pytest.fixture
    def sample_df(self):
        return pd.DataFrame({
            "step": [1, 2, 3, 4, 5], "type": ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "PAYMENT"],
            "amount": [100.0, 5000.0, 250000.0, 200.0, 50.0],
            "nameOrig": ["C1", "C2", "C3", "C4", "C5"],
            "oldbalanceOrg": [1000, 5000, 250000, 3000, 500],
            "newbalanceOrig": [900, 0, 0, 2800, 450],
            "nameDest": ["M1", "C10", "C20", "C30", "M2"],
            "oldbalanceDest": [0, 0, 0, 100, 0],
            "newbalanceDest": [0, 5000, 250000, 300, 0],
            "isFraud": [0, 1, 1, 0, 0], "isFlaggedFraud": [0, 0, 1, 0, 0],
        })

    def test_no_missing_values(self, sample_df):
        assert sample_df.isnull().sum().sum() == 0

    def test_no_duplicates(self, sample_df):
        assert sample_df.duplicated().sum() == 0

    def test_valid_types(self, sample_df):
        valid = {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}
        assert set(sample_df["type"].unique()).issubset(valid)

    def test_positive_amounts(self, sample_df):
        assert (sample_df["amount"] >= 0).all()

    def test_positive_balances(self, sample_df):
        for col in ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]:
            assert (sample_df[col] >= 0).all()

    def test_binary_fraud(self, sample_df):
        assert set(sample_df["isFraud"].unique()).issubset({0, 1})

    def test_step_range(self, sample_df):
        assert (sample_df["step"] >= 0).all()
        assert (sample_df["step"] <= 744).all()
