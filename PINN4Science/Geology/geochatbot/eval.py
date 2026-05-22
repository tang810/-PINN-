import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Union

import matplotlib

# Use a non-interactive backend only for plain server execution.
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()


# Default standalone layout:
# .
# ├── eval.py
# ├── data/Analytical_value_55K03.csv
# ├── model/geochatbot_state.pt
# └── result/

DATA_CSV = "~/public/Resource/725f3c60c0fa4fd983829de718e4095e/Analytical_value_55K03.csv"
STATE_PATH = "~/public/Resource/f06c41a071e4446eb7047dc03b49c33f/geochatbot_state.pt"
OUTPUT_DIR = "result"
ELEMENT = "cu"
# DATA_CSV = "data/Analytical_value_55K03.csv"
# STATE_PATH = "model/geochatbot_state.pt"
# OUTPUT_DIR = "result"
# ELEMENT = "cu"
SHOW_FIGURES = None  # None: show in notebook, hide during python eval.py.


def in_notebook() -> bool:
    """Return True when the code is executed by a Jupyter kernel."""
    return "ipykernel" in sys.modules


def resolve_path(path: str, base_dir: Union[str, Path] = BASE_DIR) -> str:
    """Resolve relative paths against this file/notebook directory."""
    expanded = Path(path).expanduser()
    if expanded.is_absolute():
        return str(expanded)
    return str(Path(base_dir) / expanded)


def ensure_writable_dir(path: str, fallback_name: str, base_dir: Union[str, Path] = BASE_DIR) -> str:
    """Create an output directory; fall back locally if the requested path is not writable."""
    requested = resolve_path(path, base_dir)
    try:
        os.makedirs(requested, exist_ok=True)
        test_path = os.path.join(requested, ".write_test")
        with open(test_path, "w", encoding="utf-8") as f:
            f.write("ok")
        os.remove(test_path)
        return requested
    except (PermissionError, OSError) as exc:
        fallback = resolve_path(fallback_name, base_dir)
        os.makedirs(fallback, exist_ok=True)
        print(f"[warn] cannot write to {requested}: {exc}")
        print(f"[warn] using fallback directory {fallback}")
        return fallback


def load_csv(data_csv: str) -> pd.DataFrame:
    """Load geochemical CSV and verify required coordinate columns."""
    df = pd.read_csv(data_csv)
    cols = {c.lower(): c for c in df.columns}
    if "longitude" not in cols or "latitude" not in cols:
        raise ValueError("CSV must include longitude and latitude columns.")
    return df.rename(columns={cols["longitude"]: "longitude", cols["latitude"]: "latitude"})


def validate_element(df: pd.DataFrame, element: str) -> str:
    """Find the requested element column, allowing case-insensitive names."""
    if element in df.columns:
        return element
    lower_map = {c.lower(): c for c in df.columns}
    if element.lower() in lower_map:
        return lower_map[element.lower()]
    raise ValueError(f"Element '{element}' not found in CSV columns.")


def prepare_points(df: pd.DataFrame, element: str):
    """Drop missing rows and return coordinates, values, and plotting bounds."""
    element_data = df[["longitude", "latitude", element]].dropna()
    if len(element_data) == 0:
        raise ValueError(f"No valid rows remain for element '{element}'.")

    xy = element_data[["longitude", "latitude"]].to_numpy(dtype=float)
    values = element_data[element].to_numpy(dtype=float)
    x_min, x_max = float(xy[:, 0].min()), float(xy[:, 0].max())
    y_min, y_max = float(xy[:, 1].min()), float(xy[:, 1].max())
    return xy, values, x_min, x_max, y_min, y_max


def make_grid(x_min: float, x_max: float, y_min: float, y_max: float, grid_size: int):
    """Create a regular longitude/latitude grid for interpolation."""
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, grid_size), np.linspace(y_min, y_max, grid_size))
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    return xx, yy, grid_points


def idw_interpolate(xy: np.ndarray, values: np.ndarray, grid_points: np.ndarray, power: float = 2.0) -> np.ndarray:
    """Inverse-distance weighting interpolation with sklearn acceleration when available."""
    try:
        from sklearn.neighbors import KNeighborsRegressor

        n_neighbors = min(4, len(values))
        model = KNeighborsRegressor(n_neighbors=n_neighbors, weights="distance")
        model.fit(xy, values)
        return model.predict(grid_points)
    except Exception:
        eps = 1e-12
        out = np.zeros(grid_points.shape[0], dtype=float)
        for i, point in enumerate(grid_points):
            distances = np.sqrt(((xy - point) ** 2).sum(axis=1)) + eps
            weights = 1.0 / (distances**power)
            out[i] = np.sum(weights * values) / np.sum(weights)
        return out


def save_heatmap_png(values_grid: np.ndarray, output_path: str, title: str, extent=None):
    """Save a static heatmap PNG. This is the primary notebook-visible artifact."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.figure(figsize=(7, 5))
    plt.imshow(values_grid, cmap="plasma", origin="lower", extent=extent, aspect="auto")
    plt.colorbar(label="value")
    plt.title(title)
    plt.xlabel("longitude")
    plt.ylabel("latitude")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_observation_scatter(xy: np.ndarray, values: np.ndarray, output_path: str, element: str):
    """Save a scatter plot of original observation samples for evaluation context."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.figure(figsize=(7, 5))
    sc = plt.scatter(xy[:, 0], xy[:, 1], c=values, cmap="plasma", s=28, edgecolors="black", linewidths=0.3)
    plt.colorbar(sc, label=element)
    plt.title(f"{element} observation samples")
    plt.xlabel("longitude")
    plt.ylabel("latitude")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_json(data: dict, output_path: str):
    """Save a UTF-8 JSON summary."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def display_images(image_paths, show_figures=None):
    """Display generated PNG files inline in notebooks while still saving them to disk."""
    if show_figures is None:
        show_figures = in_notebook()
    if not show_figures:
        return

    try:
        from IPython.display import Image, display
    except ImportError:
        print("[warn] IPython is not available, skip inline image display.")
        return

    for image_path in image_paths:
        if os.path.exists(image_path):
            print(f"Display figure: {image_path}")
            display(Image(filename=image_path))


def load_state(state_path: str):
    """Load the small training-state checkpoint if it exists."""
    if not os.path.exists(state_path):
        print(f"[warn] checkpoint not found: {state_path}")
        return {}
    return torch.load(state_path, map_location="cpu")


def eval_geochatbot(
    data_csv: str = DATA_CSV,
    state_path: str = STATE_PATH,
    output_dir: str = OUTPUT_DIR,
    element: str = ELEMENT,
    grid_size: int = 80,
    base_dir: Union[str, Path] = BASE_DIR,
    show_figures=SHOW_FIGURES,
):
    """Evaluate by regenerating a quick IDW map and sample summary from the CSV and checkpoint state."""
    base_dir = Path(base_dir).expanduser().resolve()
    data_csv = resolve_path(data_csv, base_dir)
    state_path = resolve_path(state_path, base_dir)
    output_dir = ensure_writable_dir(output_dir, "result", base_dir)

    state = load_state(state_path)
    if state.get("element"):
        element = state["element"]
    if state.get("grid_size"):
        grid_size = min(int(state["grid_size"]), int(grid_size))

    df = load_csv(data_csv)
    element = validate_element(df, element)
    xy, values, x_min, x_max, y_min, y_max = prepare_points(df, element)
    xx, yy, grid_points = make_grid(x_min, x_max, y_min, y_max, grid_size)
    extent = [x_min, x_max, y_min, y_max]

    quick_values = idw_interpolate(xy, values, grid_points).reshape(xx.shape)
    quick_png = os.path.join(output_dir, f"{element}_quick_idw_map.png")
    scatter_png = os.path.join(output_dir, f"{element}_observations.png")
    summary_path = os.path.join(output_dir, f"{element}_quick_summary.json")

    save_heatmap_png(quick_values, quick_png, f"{element} Quick IDW", extent=extent)
    save_observation_scatter(xy, values, scatter_png, element)

    summary = {
        "mode": "eval",
        "element": element,
        "data_csv": data_csv,
        "state_path": state_path,
        "state_loaded": bool(state),
        "rows": int(len(df)),
        "valid_rows": int(len(values)),
        "grid_size": int(grid_size),
        "observed_min": float(np.nanmin(values)),
        "observed_max": float(np.nanmax(values)),
        "observed_mean": float(np.nanmean(values)),
        "quick_idw_min": float(np.nanmin(quick_values)),
        "quick_idw_max": float(np.nanmax(quick_values)),
        "quick_idw_mean": float(np.nanmean(quick_values)),
        "timestamp": time.time(),
    }
    save_json(summary, summary_path)

    print(f"Working directory: {Path.cwd()}")
    print(f"Loaded data from: {data_csv}")
    print(f"Loaded checkpoint from: {state_path if state else 'not available'}")
    print(f"Saved quick IDW map to: {quick_png}")
    print(f"Saved observation plot to: {scatter_png}")
    print(f"Saved summary to: {summary_path}")
    for key in ("observed_min", "observed_max", "observed_mean", "quick_idw_min", "quick_idw_max", "quick_idw_mean"):
        print(f"{key}: {summary[key]:.8f}")

    display_images([quick_png, scatter_png], show_figures=show_figures)
    return summary


def parse_args(argv=None):
    """Parse CLI args; ignore notebook kernel args such as '-f kernel.json'."""
    if argv is None and "ipykernel" in sys.modules:
        argv = []

    parser = argparse.ArgumentParser(description="Evaluate standalone geochatbot interpolation artifacts.")
    parser.add_argument("--data_csv", type=str, default=DATA_CSV)
    parser.add_argument("--state_path", type=str, default=STATE_PATH)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--element", type=str, default=ELEMENT)
    parser.add_argument("--grid_size", type=int, default=80)
    parser.add_argument("--base_dir", type=str, default=str(BASE_DIR))
    parser.add_argument(
        "--show_figures",
        action="store_true",
        default=None,
        help="Display generated PNG maps inline when IPython is available.",
    )
    args, _ = parser.parse_known_args(argv)
    return args


def main(argv=None):
    args = parse_args(argv)
    return eval_geochatbot(
        data_csv=args.data_csv,
        state_path=args.state_path,
        output_dir=args.output_dir,
        element=args.element,
        grid_size=args.grid_size,
        base_dir=args.base_dir,
        show_figures=args.show_figures,
    )


if __name__ == "__main__":
    main()
