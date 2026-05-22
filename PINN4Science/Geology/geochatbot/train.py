import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Union

import matplotlib

# In a notebook we keep the interactive backend; on a server we use a file backend.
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
# ├── train.py
# ├── eval.py
# ├── data/Analytical_value_55K03.csv
# ├── model/geochatbot_state.pt
# └── result/
DATA_CSV = "data/Analytical_value_55K03.csv"
MODEL_DIR = "model"
OUTPUT_DIR = "result"
STATE_NAME = "geochatbot_state.pt"
ELEMENT = "cu"
SHOW_FIGURES = None  # None: show in notebook, hide during python train.py.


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


def kriging_like_interpolate(xy: np.ndarray, values: np.ndarray, xx: np.ndarray, yy: np.ndarray, grid_points: np.ndarray) -> np.ndarray:
    """Use an RBF surface as a lightweight kriging-like interpolation; fall back to IDW."""
    try:
        from scipy.interpolate import Rbf

        rbf = Rbf(xy[:, 0], xy[:, 1], values, function="gaussian")
        return rbf(xx, yy).reshape(-1)
    except Exception:
        return idw_interpolate(xy, values, grid_points)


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


def save_html_map(values_grid: np.ndarray, xx: np.ndarray, yy: np.ndarray, xy: np.ndarray, values: np.ndarray, element: str, output_path: str):
    """Save an optional folium HTML map when folium is installed."""
    try:
        import branca.colormap as cm
        import folium
        from folium.plugins import Draw, LocateControl, MeasureControl
    except Exception:
        return None

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    map_obj = folium.Map(location=[float(xy[:, 1].mean()), float(xy[:, 0].mean())], zoom_start=10)
    colormap = cm.LinearColormap(
        ["blue", "green", "yellow", "red"],
        vmin=float(np.nanmin(values)),
        vmax=float(np.nanmax(values)),
        caption=element,
    )

    tmp_png = os.path.join(os.path.dirname(output_path), "_tmp_interp_overlay.png")
    plt.figure(figsize=(6, 4))
    plt.imshow(
        values_grid,
        extent=[float(xx.min()), float(xx.max()), float(yy.min()), float(yy.max())],
        origin="lower",
        cmap="plasma",
        alpha=0.8,
    )
    plt.axis("off")
    plt.savefig(tmp_png, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close()

    folium.raster_layers.ImageOverlay(
        image=tmp_png,
        bounds=[[float(yy.min()), float(xx.min())], [float(yy.max()), float(xx.max())]],
        opacity=0.7,
    ).add_to(map_obj)

    for lon_lat, val in zip(xy, values):
        folium.CircleMarker(
            location=[float(lon_lat[1]), float(lon_lat[0])],
            radius=4,
            color="blue",
            fill=True,
            fill_color="blue",
            fill_opacity=0.6,
            popup=f"{element}: {float(val):.4f}",
        ).add_to(map_obj)

    MeasureControl().add_to(map_obj)
    LocateControl().add_to(map_obj)
    Draw().add_to(map_obj)
    colormap.add_to(map_obj)
    map_obj.save(output_path)

    try:
        os.remove(tmp_png)
    except OSError:
        pass
    return output_path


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


def train_geochatbot(
    data_csv: str = DATA_CSV,
    element: str = ELEMENT,
    model_dir: str = MODEL_DIR,
    output_dir: str = OUTPUT_DIR,
    grid_size: int = 100,
    base_dir: Union[str, Path] = BASE_DIR,
    show_figures=SHOW_FIGURES,
):
    """Build interpolation artifacts and save the reusable geochatbot state checkpoint."""
    base_dir = Path(base_dir).expanduser().resolve()
    data_csv = resolve_path(data_csv, base_dir)
    model_dir = ensure_writable_dir(model_dir, "model", base_dir)
    output_dir = ensure_writable_dir(output_dir, "result", base_dir)

    df = load_csv(data_csv)
    element = validate_element(df, element)
    xy, values, x_min, x_max, y_min, y_max = prepare_points(df, element)
    xx, yy, grid_points = make_grid(x_min, x_max, y_min, y_max, grid_size)
    extent = [x_min, x_max, y_min, y_max]

    print(f"Working directory: {Path.cwd()}")
    print(f"Loaded data from: {data_csv}")
    print(f"Element: {element}")
    print(f"Rows: {len(df)}, valid rows: {len(values)}, grid_size: {grid_size}")

    idw_values = idw_interpolate(xy, values, grid_points).reshape(xx.shape)
    kriging_values = kriging_like_interpolate(xy, values, xx, yy, grid_points).reshape(xx.shape)

    idw_png = os.path.join(output_dir, f"{element}_idw_map.png")
    kriging_png = os.path.join(output_dir, f"{element}_kriging_map.png")
    idw_html = os.path.join(output_dir, f"{element}_idw_map.html")
    kriging_html = os.path.join(output_dir, f"{element}_kriging_map.html")
    summary_path = os.path.join(output_dir, f"{element}_summary.json")
    state_path = os.path.join(model_dir, STATE_NAME)

    save_heatmap_png(idw_values, idw_png, f"{element} IDW", extent=extent)
    save_heatmap_png(kriging_values, kriging_png, f"{element} Kriging-like", extent=extent)
    idw_html_saved = save_html_map(idw_values, xx, yy, xy, values, element, idw_html)
    kriging_html_saved = save_html_map(kriging_values, xx, yy, xy, values, element, kriging_html)

    summary = {
        "mode": "train",
        "element": element,
        "data_csv": data_csv,
        "rows": int(len(df)),
        "valid_rows": int(len(values)),
        "grid_size": int(grid_size),
        "idw_min": float(np.nanmin(idw_values)),
        "idw_max": float(np.nanmax(idw_values)),
        "idw_mean": float(np.nanmean(idw_values)),
        "kriging_min": float(np.nanmin(kriging_values)),
        "kriging_max": float(np.nanmax(kriging_values)),
        "kriging_mean": float(np.nanmean(kriging_values)),
        "timestamp": time.time(),
    }
    save_json(summary, summary_path)

    # This checkpoint is intentionally small: it records the trained/interpolated artifact state.
    checkpoint = {
        "element": element,
        "data_csv": data_csv,
        "grid_size": int(grid_size),
        "bounds": {"x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max},
        "summary": summary,
        "output_files": [idw_png, kriging_png, summary_path],
        "html_files": [p for p in [idw_html_saved, kriging_html_saved] if p is not None],
    }
    torch.save(checkpoint, state_path)

    print(f"Saved IDW PNG to: {idw_png}")
    print(f"Saved kriging PNG to: {kriging_png}")
    if idw_html_saved:
        print(f"Saved IDW HTML to: {idw_html_saved}")
    if kriging_html_saved:
        print(f"Saved kriging HTML to: {kriging_html_saved}")
    print(f"Saved summary to: {summary_path}")
    print(f"Saved checkpoint to: {state_path}")

    display_images([idw_png, kriging_png], show_figures=show_figures)
    return checkpoint


def parse_args(argv=None):
    """Parse CLI args; ignore notebook kernel args such as '-f kernel.json'."""
    if argv is None and "ipykernel" in sys.modules:
        argv = []

    parser = argparse.ArgumentParser(description="Train standalone geochatbot interpolation artifacts.")
    parser.add_argument("--data_csv", type=str, default=DATA_CSV)
    parser.add_argument("--element", type=str, default=ELEMENT)
    parser.add_argument("--model_dir", type=str, default=MODEL_DIR)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--grid_size", type=int, default=100)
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
    return train_geochatbot(
        data_csv=args.data_csv,
        element=args.element,
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        grid_size=args.grid_size,
        base_dir=args.base_dir,
        show_figures=args.show_figures,
    )


if __name__ == "__main__":
    main()
