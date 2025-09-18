import joblib
import numpy as np
from pathlib import Path

try:
	import hnswlib  # type: ignore
except Exception as e:
	raise SystemExit("hnswlib not installed. Install with: pip install hnswlib==0.8.0") from e

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"

if not (MODELS_DIR / "X_reduced.npy").exists():
	raise SystemExit("Missing X_reduced.npy. Run train_model.py first to generate reduced vectors.")

Xr = joblib.load(MODELS_DIR / "X_reduced.npy")
Xr = Xr.astype("float32")

index = hnswlib.Index(space="l2", dim=Xr.shape[1])
index.init_index(max_elements=Xr.shape[0], ef_construction=200, M=32)
index.add_items(Xr)
index.set_ef(200)
index.save_index(str(MODELS_DIR / "hnsw.bin"))

print("HNSW index built:", MODELS_DIR / "hnsw.bin")
