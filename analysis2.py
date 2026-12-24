import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binom, hypergeom, norm

df = pd.read_csv("Audio_Features_240.csv")
print(df["category"].value_counts())

thr = df["Level_dB"].median()
df["noise_level"] = np.where(df["Level_dB"] > thr, "High", "Low")
print("threshold (median dB) =", thr)

num = ["RMS", "Peak_Amplitude", "Level_dB", "Spectral_Centroid_Hz"]

print("\n=== Part 1 ===")
for c in num:
    s = df[c]
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    print(c, "| mean", round(s.mean(), 4), "median", round(s.median(), 4),
          "mode", round(s.mode()[0], 4))
    print("   Q1", round(q1, 4), "Q3", round(q3, 4), "IQR", round(q3 - q1, 4),
          "var", round(s.var(), 6), "std", round(s.std(), 4),
          "skew", round(s.skew(), 3))
    if c != "Level_dB":
        print("   CV", round(s.std() / s.mean(), 3))

df["category"].value_counts().plot(kind="bar")
plt.ylabel("Count"); plt.title("Clips per category"); plt.tight_layout()
plt.savefig("bar_category.png", dpi=300); plt.close()

n = len(df)
k = int(np.ceil(1 + 3.3 * np.log10(n)))
print("Sturges classes k =", k)
plt.hist(df["Level_dB"], bins=k, edgecolor="black")
plt.xlabel("Level (dB)"); plt.ylabel("Frequency")
plt.savefig("hist_level.png", dpi=300); plt.close()

m, sd = df["Level_dB"].mean(), df["Level_dB"].std()
for kk in (1, 2, 3):
    inside = ((df["Level_dB"] > m - kk*sd) & (df["Level_dB"] < m + kk*sd)).mean()
    print("Empirical rule", kk, "std:", round(inside * 100, 1), "%")

print("\n=== Part 2 ===")
A = df["noise_level"] == "High"
B = df["category"].isin(["airplane", "car_horn", "chainsaw"])
print("NEW VERSION - B = airplane, car_horn, chainsaw")
print(pd.crosstab(A, B, margins=True))
PA, PB, PAB, PAuB = A.mean(), B.mean(), (A & B).mean(), (A | B).mean()
print("P(A)", PA, "P(B)", PB, "P(A and B)", PAB, "P(A or B)", PAuB)
print("P(A|B)", PAB / PB, "P(B|A)", PAB / PA)
print("independent? P(A)P(B) =", PA * PB, "vs P(A and B) =", PAB)

print("\n=== Part 3 ===")
N = len(df); S = int(A.sum()); ns = 10; p = S / N; x = 5
print("Binomial     P(X=5)", binom.pmf(x, ns, p), "P(X>=5)", binom.sf(x - 1, ns, p))
print("Hypergeom    P(X=5)", hypergeom.pmf(x, N, S, ns), "P(X>=5)", hypergeom.sf(x - 1, N, S, ns))
print("mean", ns * p, "| var binom", ns * p * (1 - p),
      "| var hyper", ns * p * (1 - p) * (N - ns) / (N - 1))
rng = np.random.default_rng(1)
flags = A.to_numpy()
draws = np.array([rng.choice(flags, 10, replace=False).sum() for _ in range(20000)])
print("Simulated P(X=5)", (draws == 5).mean(), "P(X>=5)", (draws >= 5).mean())

print("\n=== Part 4 ===")
L = df["Level_dB"]
mu, sigma = L.mean(), L.std()
a, b = mu - sigma / 2, mu + sigma / 2
print("Normal P(X<a) theory", norm.cdf(a, mu, sigma), "observed", (L < a).mean())
print("Normal P(a<X<b) theory", norm.cdf(b, mu, sigma) - norm.cdf(a, mu, sigma),
      "observed", ((L > a) & (L < b)).mean())
print("Normal 90th pct theory", norm.ppf(0.9, mu, sigma), "observed", L.quantile(0.9))
C = df["Spectral_Centroid_Hz"]
lam = 1 / C.mean(); t = 1.5 * C.mean()
print("Exponential P(X>t) theory", np.exp(-lam * t), "observed", (C > t).mean())

print("\n=== Part 5 ===")
X, Y = df["RMS"], df["Peak_Amplitude"]
cov = np.cov(X, Y, ddof=1)[0, 1]
print("cov", cov, "corr", np.corrcoef(X, Y)[0, 1])
W = X + 2 * Y
print("E[W]   theory", X.mean() + 2 * Y.mean(), "direct", W.mean())
print("Var(W) theory", X.var(ddof=1) + 4 * Y.var(ddof=1) + 4 * cov,
      "direct", W.var(ddof=1))

fig, ax = plt.subplots(2, 2, figsize=(12, 8))
df["category"].value_counts().plot(kind="bar", ax=ax[0, 0], title="Clips per category")
ax[0, 1].hist(L, bins=k, edgecolor="black"); ax[0, 1].set_title("Level (dB)")
ax[1, 0].scatter(X, Y, s=10); ax[1, 0].set_title("RMS vs Peak")
ax[1, 1].hist(C, bins=k, edgecolor="black"); ax[1, 1].set_title("Spectral Centroid (Hz)")
plt.tight_layout(); plt.savefig("dashboard.png", dpi=300); plt.close()
print("\nDone. Figures saved.")