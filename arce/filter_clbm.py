"""
============================================================
ARCE

Canonical Lung Beat Model (CLBM)

Candidate Verification Module

Author : Supriya Rao
============================================================
"""

import joblib
import pandas as pd


class CLBM:

    def __init__(self, model_path, feature_columns):

        self.model = joblib.load(model_path)

        self.feature_columns = feature_columns

    def predict(self, feature_df):
        """
        Predict canonical respiratory cycles.
        """

        X = feature_df[self.feature_columns]

        prediction = self.model.predict(X)

        score = self.model.decision_function(X)

        result = feature_df.copy()

        result["prediction"] = prediction

        result["score"] = score

        return result

    def accepted(self, feature_df):

        result = self.predict(feature_df)

        return result[
            result["prediction"] == 1
        ].reset_index(drop=True)