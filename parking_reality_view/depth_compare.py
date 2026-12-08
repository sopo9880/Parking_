"""Compare local monocular depth models on the video-only geometry outputs."""
import argparse
import json
from pathlib import Path
import platform
from time import perf_counter

import cv2 as cv
import numpy as np
from scipy.stats import spearmanr

from reconstruct import caption, image_write, progress

V2 = "depth-anything/Depth-Anything-V2-Small-hf"
V2_REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"
DA3 = "zerochocobo/DepthAnything3_ONNX"
DA3_REVISION = "1b9497b3fe0ef102692dbcaa5e0ce5639c861b41"


def load_v2(device):
    import torch
    import transformers

    torch.set_num_threads(4)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the current PyTorch environment.")
    processor = transformers.AutoImageProcessor.from_pretrained(
        V2, revision=V2_REVISION, local_files_only=True, use_fast=False)
    model = transformers.AutoModelForDepthEstimation.from_pretrained(
        V2, revision=V2_REVISION, local_files_only=True).eval().to(device)

    @torch.inference_mode()
    def infer(rgb):
        inputs = processor(images=rgb, return_tensors="pt").to(device)
        depth = model(**inputs).predicted_depth[0].cpu().numpy()
        return cv.resize(depth, (rgb.shape[1], rgb.shape[0]), interpolation=cv.INTER_LINEAR)

    def resources():
        if device == "cpu":
            return {}
        return {"gpu": torch.cuda.get_device_name(),
                "torch_cuda": torch.version.cuda,
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}

    return infer, {"model": V2, "revision": V2_REVISION, "device": device,
                   "torch": torch.__version__, "transformers": transformers.__version__,
                   "input_preprocessing": "published HF image processor",
                   "weights_license": "Apache-2.0", "raw_quantity": "relative_inverse_depth"}, resources


def load_da3():
    from huggingface_hub import hf_hub_download
    import onnxruntime as ort

    path = hf_hub_download(DA3, "da3_small.onnx", revision=DA3_REVISION, local_files_only=True)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])

    def infer(rgb):
        square = cv.resize(rgb, (518, 518), interpolation=cv.INTER_CUBIC)
        depth = session.run(["depth"], {"image": square[None]})[0][0]
        return cv.resize(depth, (rgb.shape[1], rgb.shape[0]), interpolation=cv.INTER_LINEAR)

    return infer, {"model": DA3, "revision": DA3_REVISION, "provider": "CPUExecutionProvider",
                   "onnxruntime": ort.__version__, "input_preprocessing": "RGB uint8 resized to 518x518",
                   "weights_license": "Apache-2.0 upstream DA3-SMALL", "raw_quantity": "relative_depth"}, dict


def read_image(path, flags=cv.IMREAD_COLOR):
    image = cv.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), flags)
    if image is None:
        raise ValueError(f"Invalid image: {path.name}")
    return image


def near_score(raw, name):
    return raw if name == "V2 Small" else -raw


def rank_agreement(a, b, valid):
    if valid.sum() < 32 or np.ptp(a[valid]) == 0 or np.ptp(b[valid]) == 0:
        return None
    return float(spearmanr(a[valid], b[valid]).statistic)


def color_depth(near, valid):
    if not valid.any():
        return np.zeros((*near.shape, 3), dtype=np.uint8)
    low, high = np.quantile(near[valid], [.02, .98])
    color = np.zeros(near.shape, dtype=np.uint8)
    if high > low:
        color[valid] = np.round(np.clip((near[valid] - low) / (high - low), 0, 1) * 255).astype(np.uint8)
    preview = cv.applyColorMap(color, cv.COLORMAP_INFERNO)
    preview[~valid] = (34, 35, 41)
    return preview


def run(root, output, v2_device):
    started = perf_counter()
    report = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    active = [name for name, tile in report["tiles"].items()
              if tile["status"] == "ACTIVE_VIEW_CANDIDATE"]
    if not active:
        raise ValueError("No active view candidates in geometry results.")
    output.mkdir(parents=True, exist_ok=False)
    cv.setNumThreads(4)
    progress("Loading two local depth models", started, started)
    models = {}
    warm_input = cv.cvtColor(read_image(root / active[0] / "appearance.png"), cv.COLOR_BGR2RGB)
    for name, load in (("V2 Small", lambda: load_v2(v2_device)), ("DA3 Small", load_da3)):
        stamp = perf_counter()
        infer, meta, resources = load()
        meta["load_seconds"] = perf_counter() - stamp
        meta["image_seconds"] = []
        stamp = perf_counter()
        infer(warm_input)
        meta["warmup_seconds"] = perf_counter() - stamp
        models[name] = infer, meta, resources
    metrics = {"coordinate_system": "rectified_pixels_with_camera_local_relative_depth",
               "geometry_status": "UNKNOWN", "python": platform.python_version(),
               "comparison": "ordinal agreement on low-motion pixels, never accuracy",
               "models": {name: meta for name, (_, meta, _) in models.items()}, "tiles": {}}
    all_rows = []
    stage = perf_counter()
    total_calls = len(active) * 3 * len(models)
    finished = 0
    for tile in active:
        path = root / tile
        images = [read_image(path / f"{name}.png") for name in ("appearance", "subset-a", "subset-b")]
        stable = read_image(path / "temporal-stability.png", cv.IMREAD_GRAYSCALE).astype(bool)
        panels = [caption(images[0], tile.replace("_", " ").title() + " | CCTV composite")]
        maps = {}
        stats = {}
        export = {"low_temporal_variation_mask": stable}
        for name, (infer, meta, _) in models.items():
            estimates = []
            for image in images:
                stamp = perf_counter()
                raw = infer(cv.cvtColor(image, cv.COLOR_BGR2RGB))
                meta["image_seconds"].append(perf_counter() - stamp)
                estimates.append(raw)
                finished += 1
            near = [near_score(raw, name) for raw in estimates]
            valid = stable & np.isfinite(near).all(axis=0)
            maps[name] = near[0]
            stats[name] = {"subset_rank_agreement": rank_agreement(near[1], near[2], valid),
                           "preview_fraction": float(valid.mean())}
            key = name.split()[0].lower()
            export[f"{key}_composite_raw"] = estimates[0]
            export[f"{key}_preview_mask"] = valid
            panels.append(caption(color_depth(near[0], valid), name + " | relative depth"))
        agreement_mask = stable & np.isfinite(tuple(maps.values())).all(axis=0)
        stats["cross_model_rank_agreement"] = rank_agreement(*maps.values(), agreement_mask)
        metrics["tiles"][tile] = stats
        np.savez_compressed(output / f"{tile}-relative-depth.npz", **export)
        all_rows.append(np.hstack(panels))
        estimate = (perf_counter() - stage) / finished * (total_calls - finished)
        progress(f"Depth {finished}/{total_calls}", started, stage, estimate)

    for _, meta, resources in models.values():
        meta.update(resources())
        meta["latency_p50_p95_p99_ms"] = (1000 * np.quantile(meta["image_seconds"], [.50, .95, .99])).tolist()
    comparison = np.vstack(all_rows)
    header = np.full((46, comparison.shape[1], 3), (20, 21, 25), dtype=np.uint8)
    cv.putText(header, "Parking Reality View / Study 77", (12, 19), cv.FONT_HERSHEY_SIMPLEX,
               .58, (240, 240, 240), 1, cv.LINE_AA)
    cv.putText(header, "Camera-local predictions | Warm = nearer within each map | Gray = UNKNOWN",
               (12, 37), cv.FONT_HERSHEY_SIMPLEX, .47, (185, 193, 205), 1, cv.LINE_AA)
    image_write(output / "depth-comparison.png", np.vstack([header, comparison]))
    metrics["elapsed_seconds"] = perf_counter() - started
    (output / "depth-metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False),
                                            encoding="utf-8")
    progress("Depth comparison finished", started, stage, 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path, help="Existing local output from reconstruct.py")
    parser.add_argument("output", type=Path, help="A new, local-only output folder")
    parser.add_argument("--v2-device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    run(args.geometry, args.output, args.v2_device)
