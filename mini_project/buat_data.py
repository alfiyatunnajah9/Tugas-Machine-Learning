"""Buat dataset SINTETIS (simulasi, BUKAN data pasien) untuk latihan."""
import numpy as np, pandas as pd

r = np.random.default_rng(42); n = 1000
d = pd.DataFrame({
    "umur": r.integers(17, 71, n),
    "imt": r.normal(24.5, 4.2, n).clip(15, 45).round(1),
    "heartburn": r.poisson(1.8, n).clip(0, 14),
    "regurgitasi": r.poisson(1.4, n).clip(0, 14),
    "pedas_asam": r.integers(0, 15, n),
    "kopi": r.poisson(1.2, n).clip(0, 8),
    "jeda_tidur": r.uniform(0, 5, n).round(1),
    "merokok": r.binomial(1, 0.25, n),
    "stres": r.integers(1, 11, n),
})
# Bobot di bawah adalah ASUMSI simulasi, bukan temuan medis
z = (.55*d.heartburn + .45*d.regurgitasi + .10*(d.imt-24) + .07*d.pedas_asam + .18*d.kopi
     - .40*d.jeda_tidur + .6*d.merokok + .12*d.stres + .01*d.umur - 2.8)
d["asam_lambung"] = r.binomial(1, 1/(1+np.exp(-z)))
d.to_csv("Data/asam_lambung.csv", index=False)
