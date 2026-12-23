"""E2-B depth runner (copied from the E2-A benchmark runner)
E2-A depth candidate runner (ISOLATED E2 env, `python -I`, offline): Depth Anything V2 Small, per frame.
Output is RELATIVE inverse depth (affine-invariant disparity; larger = nearer), NOT metric distance.
Writes <out>/d_XXXX.png (16-bit, per-frame min-max normalised, at half resolution) + <out>/raw_XXXX.npy (float16 raw,
for consistency metrics) + run.json (timing, device, peak RSS, swap).
usage: python -I env_depth.py MODEL_ID OUT_DIR SPEC_JSON   (SPEC: {src, first, count, pattern?, w, h})"""
import json, os, resource, sys, time
from pathlib import Path
import numpy as np, torch, transformers
from PIL import Image
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
sys.path.insert(0, str(Path(__file__).parent))
from sam_runner import frames, swap_mb


def main(model_id, out, spec):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    sw0 = swap_mb(); t0 = time.time()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(model_id, use_fast=False)
    model = AutoModelForDepthEstimation.from_pretrained(model_id).to(dev).eval()
    t_load = time.time() - t0; t1 = time.time(); k = 0
    for i, f in enumerate(frames(spec)):
        inp = proc(images=Image.fromarray(f), return_tensors="pt").to(dev)
        with torch.inference_mode():
            pd = model(**inp).predicted_depth
        d = torch.nn.functional.interpolate(pd[None], size=(spec["h"] // 2, spec["w"] // 2), mode="bicubic", align_corners=False)[0, 0].float().cpu().numpy()
        np.save(out / f"raw_{spec['first'] + i:04d}.npy", d.astype(np.float16))
        dn = (d - d.min()) / max(float(d.max() - d.min()), 1e-6)
        Image.fromarray((dn * 65535).astype(np.uint16)).save(out / f"d_{spec['first'] + i:04d}.png"); k += 1
    t_inf = time.time() - t1
    rec = {"model": model_id, "device": dev, "torch": torch.__version__, "transformers": transformers.__version__, "frames": k, "load_s": round(t_load, 2),
           "infer_s": round(t_inf, 2), "s_per_frame": round(t_inf / max(k, 1), 3), "input_size": str(proc.size),
           "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1),
           "mps_driver_mb": round(torch.mps.driver_allocated_memory() / 1e6, 1) if dev == "mps" else None,
           "swap_mb_before": sw0, "swap_mb_after": swap_mb(), "spec": spec}
    (out / "run.json").write_text(json.dumps(rec, indent=1)); print(json.dumps({k_: v for k_, v in rec.items() if k_ != "spec"}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], json.loads(Path(sys.argv[3]).read_text()))
