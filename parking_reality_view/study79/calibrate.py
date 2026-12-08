"""Calibrate each camera independently with public checkpoints kept on this PC."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import torch

from reconstruct import image_write
from track import PROTOCOL, VIEWS


def values(tensor):
    return tensor.detach().cpu().numpy()


def finite(value):
    return float(value) if np.isfinite(value) else None


def line_from_camera(K, up):
    line = np.linalg.solve(np.asarray(K).T, up)
    denominator = np.linalg.norm(line[:2])
    return (line / denominator).tolist() if denominator > 1e-7 else None


def geo_estimate(model, image, device, camera_model):
    rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).to(device).float() / 255
    estimate = model.calibrate(tensor, camera_model=camera_model)
    camera, gravity = estimate["camera"], estimate["gravity"]
    K = values(camera.K)[0]
    up = values(gravity.vec3d)[0]
    sigma = {}
    for name in ("focal", "pitch", "roll", "gravity", "vfov"):
        v = values(estimate[name + "_uncertainty"]).reshape(-1)[0]
        sigma[name + ("_px" if name == "focal" else "_deg")] = finite(
            v if name == "focal" else np.degrees(v))
    return {"K": K.tolist(), "up": up.tolist(), "pitch_deg": float(np.degrees(values(gravity.pitch)[0])),
            "roll_deg": float(np.degrees(values(gravity.roll)[0])),
            "vfov_deg": float(np.degrees(values(camera.vfov)[0])),
            "hfov_deg": float(np.degrees(values(camera.hfov)[0])),
            "k1": float(values(camera.k1)[0]) if camera_model == "simple_radial" else None,
            "horizon_pinhole_equivalent": line_from_camera(K, up), "model_local_sigma": sigma,
            "mean_up_field_confidence": float(estimate["up_confidence"].mean().item()),
            "mean_latitude_field_confidence": float(estimate["latitude_confidence"].mean().item())}


def load_perspective(weights, device):
    from perspective2d.perspectivefields import PerspectiveFields, model_zoo
    from perspective2d.utils.utils import general_vfov_to_focal
    from geocalib.gravity import Gravity

    version = "Paramnet-360Cities-edina-uncentered"
    # The upstream loader resolves this URL to a Torch cache file.
    checkpoints = Path(torch.hub.get_dir()) / "checkpoints"
    checkpoint = checkpoints / weights.name
    if not checkpoint.exists() or checkpoint.resolve() != weights.resolve():
        raise FileNotFoundError("Put the Perspective Fields checkpoint under TORCH_HOME/hub/checkpoints")
    expected = Path(model_zoo[version]["weights"]).name
    if expected != weights.name:
        raise ValueError(f"Expected Perspective Fields checkpoint named {expected}")
    model = PerspectiveFields(version).eval().to(device)

    @torch.inference_mode()
    def infer(bgr):
        raw = model.inference(img_bgr=bgr)
        h, w = bgr.shape[:2]
        rx, ry, pitch, roll, vfov = [float(raw[k].reshape(-1)[0]) for k in
                                      ("pred_rel_cx", "pred_rel_cy", "pred_pitch",
                                       "pred_roll", "pred_general_vfov")]
        f = float(general_vfov_to_focal(rx, ry, h, vfov, True))
        K = [[f, 0., (.5 + rx) * w], [0., f, (.5 + ry) * h], [0., 0., 1.]]
        # Both upstream field implementations express upward gravity in camera x-right/y-down/z-forward axes.
        up = values(Gravity.from_rp(np.radians(roll).item(), np.radians(pitch).item()).vec3d)
        return {"K": K, "up": up.tolist(), "pitch_deg": pitch, "roll_deg": roll,
                "vfov_deg": vfov, "relative_principal_offset": [rx, ry],
                "horizon_pinhole_equivalent": line_from_camera(K, up), "model_local_sigma": None}

    return infer


def read_at(cap, frame):
    cap.set(cv.CAP_PROP_POS_FRAMES, int(frame))
    ok, image = cap.read()
    if not ok:
        raise OSError(f"Could not read panel frame {frame}")
    return image


def reframe(estimate, scale, origin):
    # Move the model estimate to the base panel grid after crop or x-axis stretch.
    K = np.asarray(estimate["K"], dtype=float).copy()
    K[0] /= scale[0]
    K[1] /= scale[1]
    K[:2, 2] += origin
    estimate["K_on_base_grid"] = K.tolist()
    estimate["base_horizon"] = line_from_camera(K, estimate["up"])


def collect(args):
    from geocalib import GeoCalib
    start = perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    cv.setNumThreads(3)
    torch.set_num_threads(4)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    geo = GeoCalib(str(args.models / "geocalib-pinhole.tar")).eval().to(args.device)
    radial = GeoCalib(str(args.models / "geocalib-distorted.tar")).eval().to(args.device)
    pf = load_perspective(args.perspective, args.device) if args.perspective else None
    result = {"models": ["geocalib_pinhole", "geocalib_simple_radial"] +
              (["perspective_fields_uncentered"] if pf else []), "windows": {}, "device": args.device}
    caps = {tile: cv.VideoCapture(str(args.tracks / f"{tile}-raw.mp4")) for tile in VIEWS}
    try:
        for name, a, b in PROTOCOL["windows"]:
            result["windows"][name] = {}
            for tile, cap in caps.items():
                stamps = np.linspace(a, b, 6)[1:-1]
                runs = []
                for stamp in stamps:
                    begin = perf_counter()
                    image = read_at(cap, round(stamp * PROTOCOL["sample_fps"]))
                    run = {"seconds": float(stamp), "pinhole": geo_estimate(geo, image, args.device, "pinhole"),
                           "radial": geo_estimate(radial, image, args.device, "simple_radial")}
                    if pf:
                        run["perspective_fields"] = pf(image)
                    if not runs:
                        h, w = image.shape[:2]
                        dx = round(w * .12)
                        test_area = image[:, dx:]
                        extra = geo_estimate(geo, test_area, args.device, "pinhole")
                        reframe(extra, (1, 1), (dx, 0))
                        stretched = cv.resize(image, (round(w*.85), h))
                        aspect = geo_estimate(geo, stretched, args.device, "pinhole")
                        reframe(aspect, (stretched.shape[1]/w, 1), (0, 0))
                        run["asymmetric_crop"] = extra
                        run["horizontal_squeeze"] = aspect
                        image_write(args.output / f"{tile}-{name}.png", image)
                    run["elapsed_seconds"] = perf_counter() - begin
                    runs.append(run)
                result["windows"][name][tile] = runs
                print(f"Calibration | {name} | {tile} | elapsed {perf_counter()-start:.1f}s", flush=True)
    finally:
        for cap in caps.values():
            cap.release()
    if args.device == "cuda":
        result["gpu"] = torch.cuda.get_device_name()
        result["peak_allocated_mib"] = torch.cuda.max_memory_allocated()/2**20
        result["peak_reserved_mib"] = torch.cuda.max_memory_reserved()/2**20
    result["elapsed_seconds"] = perf_counter() - start
    (args.output / "calibration.json").write_text(json.dumps(result, indent=2, allow_nan=False),
                                                  encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("tracks", "models", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--perspective", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    collect(p.parse_args())
