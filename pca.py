import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import ast
import os

# ============================================================
# CONFIGURATION
# ============================================================
DATA_PATH = "/home/intern-tech/cameraHMR(new)/cameraHMR/CameraHMR/CameraHMR/test/combined_utilized_vertices.csv"
OUT_DIR = "./pca_results_all_segments"
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# LOAD CSV
# ============================================================
df = pd.read_csv(DATA_PATH)
print("[INFO] Loaded:", df.shape)

# Drop non-numeric columns (frame index etc.)
if "frame_number" in df.columns:
    df = df.drop(columns=["frame_number"])

# ============================================================
# PARSE (x, y, z) TUPLES INTO NUMERIC COLUMNS
# ============================================================
def parse_tuple(t):
    """Convert string like '(0.1, -0.2, 0.3)' into numeric np.array."""
    try:
        return np.array(ast.literal_eval(t), dtype=float)
    except Exception:
        return np.array([np.nan, np.nan, np.nan])

parsed = df.applymap(parse_tuple)

# Convert (n_samples, n_vertices) → (n_samples, n_vertices*3)
vertex_data = np.stack(parsed.to_numpy().flatten()).reshape(len(df), -1, 3)
vertex_data_flat = vertex_data.reshape(len(df), -1)

print("[INFO] Parsed shape:", vertex_data_flat.shape)

# ============================================================
# STANDARDIZE DATA
# ============================================================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(vertex_data_flat)

# ============================================================
# PCA COMPUTATION
# ============================================================
pca = PCA()
pca.fit(X_scaled)

explained_variance_ratio = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance_ratio)

# ============================================================
# SAVE RESULTS
# ============================================================
pca_df = pd.DataFrame({
    "component": np.arange(1, len(explained_variance_ratio) + 1),
    "explained_variance_ratio": explained_variance_ratio,
    "cumulative_variance": cumulative_variance
})
pca_df.to_csv(f"{OUT_DIR}/pca_explained_variance.csv", index=False)
print(f"[INFO] Saved variance data → {OUT_DIR}/pca_explained_variance.csv")

# ============================================================
# SUMMARY STATISTICS
# ============================================================
for t in [0.9, 0.95, 0.99]:
    idx = np.argmax(cumulative_variance >= t) + 1
    print(f"[INFO] {t*100:.0f}% variance explained by {idx} components")

# ============================================================
# SCREE PLOT (CUMULATIVE VARIANCE)
# ============================================================
plt.figure(figsize=(8, 5))
plt.plot(
    pca_df["component"],
    pca_df["cumulative_variance"],
    marker="o",
    linewidth=2,
)
plt.title("Cumulative Explained Variance by PCA Components")
plt.xlabel("Principal Component")
plt.ylabel("Cumulative Variance Explained")
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/pca_cumulative_variance_plot.png", dpi=300)
plt.show()

print("[INFO] PCA complete. Results and scree plot saved in:", OUT_DIR)
