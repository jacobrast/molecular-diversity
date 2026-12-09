"""Fit a fragprint/Tanimoto photoswitch predictor to published spectra."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


BANDS = (
    "E isomer pi-pi* wavelength in nm",
    "Z isomer pi-pi* wavelength in nm",
    "E isomer n-pi* wavelength in nm",
    "Z isomer n-pi* wavelength in nm",
)


def fragprints(smiles: list[str]) -> np.ndarray:
    fingerprint = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
    fragments = [function for name, function in Descriptors.descList if name.startswith("fr_")]
    vectors = []
    with rdBase.BlockLogs():
        for text in smiles:
            molecule = Chem.MolFromSmiles(text)
            if molecule is None:
                raise ValueError(f"Invalid SMILES: {text}")
            vectors.append(np.r_[fingerprint.GetFingerprintAsNumPy(molecule), [f(molecule) for f in fragments]])
    return np.asarray(vectors, dtype=float)


def tanimoto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dot = a @ b.T
    return dot / (np.sum(a * a, axis=1)[:, None] + np.sum(b * b, axis=1)[None, :] - dot)


def score_photoswitches(dataset: Path, proposals: list[str]) -> dict:
    """Fit the four-band rank-one kernel by exact Gaussian marginal likelihood.

    The source model uses a variational GP with one Gaussian likelihood per
    band. Exact conditioning is available for those Gaussian observations.
    Training spectra in the source CSV span multiple solvents.
    """
    with dataset.open(newline="") as source:
        rows = list(csv.DictReader(source))
    features = fragprints([row["SMILES"] for row in rows])
    observations = [(i, band, float(row[column])) for band, column in enumerate(BANDS)
                    for i, row in enumerate(rows) if row[column].strip()]
    sample, band, measured = (np.asarray(column) for column in zip(*observations, strict=True))
    target_mean, target_scale = float(measured.mean()), float(measured.std())
    target = (measured - target_mean) / target_scale
    kernel = tanimoto(features, features)[np.ix_(sample, sample)]
    same_band = band[:, None] == band[None, :]
    eye = np.eye(len(target))
    membership = np.eye(len(BANDS))[band]

    def fit_state(vector):
        weights, diagonal, noise = vector[:4], np.exp(vector[4:8]), np.exp(vector[8:])
        per_sample = weights[band]
        cov = kernel * (per_sample[:, None] * per_sample[None, :] + same_band * diagonal[band])
        cov.flat[::len(cov) + 1] += noise[band] + 1e-8
        factor = cho_factor(cov, lower=True, check_finite=False)
        inverse = cho_solve(factor, eye, check_finite=False)
        mu = (inverse @ target).sum() / inverse.sum()
        residual = target - mu
        return weights, diagonal, noise, factor, inverse, mu, residual, inverse @ residual

    def loss(vector):
        weights, diagonal, noise, factor, inverse, _, residual, alpha = fit_state(vector)
        cost = 0.5 * residual @ alpha + np.log(factor[0].diagonal()).sum()
        derivative = 0.5 * (inverse - np.outer(alpha, alpha))
        weighted = derivative * kernel
        diag_gradient = np.diag(derivative) @ membership * noise
        coregion_gradient = np.diag(membership.T @ weighted @ membership) * diagonal
        weight_gradient = 2 * (membership.T @ weighted @ weights[band])
        return cost, np.r_[weight_gradient, coregion_gradient, diag_gradient]

    initial = np.r_[np.full(4, 0.3), np.full(4, -1.0), np.full(4, -3.0)]
    result = minimize(loss, initial, jac=True, method="L-BFGS-B",
                      bounds=[(-10.0, 10.0)] * 4 + [(-14.0, 5.0)] * 8,
                      options={"maxiter": 300, "ftol": 1e-10})
    if not result.success:
        raise RuntimeError(f"Photoswitch GP optimization failed: {result.message}")
    weights, diagonal, _, factor, _, mu, _, alpha = fit_state(result.x)
    similarity = tanimoto(fragprints(proposals), features)
    output = []
    for smiles, similarities in zip(proposals, similarity, strict=True):
        bands = np.arange(2)
        cross = similarities[sample] * (weights[bands, None] * weights[band] +
                                        (bands[:, None] == band) * diagonal[bands, None])
        mean = target_mean + target_scale * (mu + cross @ alpha)
        prior = np.outer(weights[:2], weights[:2]) + np.diag(diagonal[:2])
        cov = (prior - cross @ cho_solve(factor, cross.T)) * target_scale ** 2
        e, z = map(float, mean)
        output.append({"smiles": smiles, "E_nm": e, "Z_nm": z, "separation_nm": abs(e - z),
                       "E_posterior_sd_nm": float(np.sqrt(max(0.0, cov[0, 0]))),
                       "Z_posterior_sd_nm": float(np.sqrt(max(0.0, cov[1, 1]))),
                       "passes_predicted_bounds": 450 <= e <= 600 and abs(e - z) > 40,
                       "max_training_similarity": float(similarities.max())})
    return {"training_observations_per_band": dict(zip(BANDS, np.bincount(band).tolist(), strict=True)),
            "optimization_iterations": int(result.nit), "predictions": output}
