import numpy as np


def widen_band(pred, factor):
    middle = pred[:, 1:2]
    return middle + factor * (pred - middle)


def blend_bands(booster_pred, qrf_pred, weight, booster_widen, qrf_widen):
    return (
        weight * widen_band(booster_pred, booster_widen)
        + (1 - weight) * widen_band(qrf_pred, qrf_widen)
    )


class QuantileBlend:
    def __init__(self, booster, qrf, weight, booster_widen, qrf_widen):
        self.booster = booster
        self.qrf = qrf
        self.weight = weight
        self.booster_widen = booster_widen
        self.qrf_widen = qrf_widen

    def predict(self, X):
        return blend_bands(
            self.booster.predict(X), self.qrf.predict(X),
            self.weight, self.booster_widen, self.qrf_widen,
        )
