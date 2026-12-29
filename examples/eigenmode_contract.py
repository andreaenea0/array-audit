"""Independent finite-difference Dirichlet eigenproblem; no downloaded inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import subspace_angles
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import eigsh

from array_audit import compare
from array_audit_contracts import compare_balance, compare_subspace


def run(root, n):
    root.mkdir(exist_ok=True, parents=True)
    h = 1 / (n + 1)
    x = np.arange(1, n + 1) * h
    T = (
        diags(
            [-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1], format="csr"
        )
        / h**2
    )
    A = kron(eye(n), T, format="csr") + kron(T, eye(n), format="csr")
    Y, X = np.meshgrid(x, x, indexing="ij")
    U = np.stack(
        [
            (np.sin(np.pi * X) * np.sin(2 * np.pi * Y)).ravel(),
            (np.sin(2 * np.pi * X) * np.sin(np.pi * Y)).ravel(),
        ],
        axis=1,
    )
    U /= np.linalg.norm(U, axis=0)
    lam = (4 * np.sin(np.pi * h / 2) ** 2 + 4 * np.sin(np.pi * h) ** 2) / h**2
    assert np.linalg.norm(A @ U - U * lam) < 1e-8
    ref = root / "reference.npy"
    np.save(ref, U)
    results = {}
    for name, B in [("equivalent", A), ("perturbed", A + diags(25 * X.ravel()))]:
        E, V = eigsh(
            B,
            k=5,
            which="SM",
            tol=1e-12,
            v0=np.random.default_rng(42).normal(size=n * n),
        )
        order = np.argsort(E)
        E = E[order]
        V = V[:, order]
        Q = V[:, 1:3]
        residual = float(np.linalg.norm(B @ Q - Q * E[1:3]))
        assert residual < 1e-7
        if name == "equivalent":
            assert np.max(np.abs(E[1:3] - lam)) < 1e-8
        path = root / (name + ".npy")
        np.save(path, Q)
        point = compare(ref, path, atol=1e-6, rtol=1e-5)
        sub = compare_subspace(ref, path, max_sin=1e-6, chunk_rows=256)
        dense = float(np.sin(subspace_angles(U, Q)).max())
        assert abs(sub["max_sin"] - dense) < 1e-12
        assert sub["passed"] == (name == "equivalent")
        assert not point["passed"]
        results[name] = {
            "eigenvalues": E[1:3].tolist(),
            "residual_frobenius": residual,
            "pointwise_failures": int(
                U.size - point["statistics"]["tolerance_matches"]
            ),
            "max_principal_sin": sub["max_sin"],
            "dense_oracle": dense,
            "subspace_pass": sub["passed"],
        }
    # An unweighted periodic finite-volume diffusion update in exactly
    # representable dyadic cell mass; manufactured perturbation is coherent.
    a = 1 + np.arange(4096, dtype=np.float64).reshape(64, 64) / 1024
    b = (a + np.roll(a, 1, axis=0) + np.roll(a, -1, axis=0) + np.roll(a, 1, axis=1)) / 4
    paths = [root / (k + ".npy") for k in ("mass_before", "mass_after", "mass_biased")]
    np.save(paths[0], a)
    np.save(paths[1], b)
    np.save(paths[2], b + 2**-30)
    good = compare_balance(paths[0], paths[1], atol=0.0)
    bad = compare_balance(paths[1], paths[2], atol=1e-7)
    point = compare(paths[1], paths[2], atol=1e-8)
    assert good["passed"] and not bad["passed"] and point["passed"]
    results["conservation"] = {
        "cell_count": a.size,
        "periodic_update": good["passed"],
        "pointwise_biased_pass": point["passed"],
        "balance_biased_pass": bad["passed"],
        "drift": bad["drift"],
        "budget": bad["budget"],
    }
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n", type=int, default=64)
    args = p.parse_args()
    print(json.dumps(run(args.out, args.n), indent=2))
