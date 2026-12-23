"""E2-B segmentation runner (copied from the E2-A benchmark runner; production outputs at FULL resolution by default)
E2-A segmentation candidate runner (executes in the ISOLATED E2 env, `python -I`, offline).
SAM 2.1 video (transformers Sam2VideoModel), same prompts for every checkpoint. Frames are decoded read-only with ffmpeg
(a video range, or an image-sequence pattern). The stock processor needs torchvision (not installed): the same
preprocessing is done manually (video_preprocessor_config: RGB, 1024x1024 bilinear, /255, ImageNet mean/std).
Writes <out>/f_XXXX.png (8-bit probability; full resolution unless spec.out_div) + <out>/run.json (timing, device, peak RSS, swap).
usage: python -I env_sam.py MODEL_ID OUT_DIR SPEC_JSON   (SPEC: {src, first, count, pattern?, pos, neg, w, h})"""
import hashlib, json, os, resource, shutil, subprocess, sys, time
FFMPEG = shutil.which("ffmpeg") or "/usr/local/bin/ffmpeg"     # absolute: background runners get a minimal PATH
from pathlib import Path
import numpy as np, torch, transformers
import torch.nn.functional as Fn
from PIL import Image
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from transformers import Sam2VideoModel, Sam2VideoProcessor
from transformers.models.sam2_video.modeling_sam2_video import Sam2VideoInferenceSession


def swap_mb():
    s = subprocess.run(["/usr/sbin/sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    return float(s.split("used =")[1].split("M")[0])


def frames(spec):
    W, H = spec["w"], spec["h"]
    if spec.get("pattern"):
        cmd = [FFMPEG, "-v", "error", "-start_number", str(spec["first"]), "-i", spec["pattern"], "-frames:v", str(spec["count"]),
               "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    else:
        crop = spec.get("crop")                     # [x, y, w, h] in display pixels: W, H are then the crop size
        cf = f",crop={crop[2]}:{crop[3]}:{crop[0]}:{crop[1]}" if crop else ""
        cmd = [FFMPEG, "-v", "error", "-i", spec["src"], "-vf",
               f"select='between(n\\,{spec['first']}\\,{spec['first'] + spec['count'] - 1})'{cf},scale={W}:{H}",
               "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    for _ in range(spec["count"]):
        b = p.stdout.read(W * H * 3)
        if len(b) < W * H * 3: break
        yield np.frombuffer(b, np.uint8).reshape(H, W, 3)
    p.stdout.close(); p.wait()


sys.path.insert(0, str(Path(__file__).parent))   # python -I drops the script dir
from sam_runner_sig import align_sig  # noqa: E402  (same file the host imports)


def _prob(o, spec):
    lo = o.pred_masks.float()
    while lo.dim() > 4: lo = lo[0]
    if lo.dim() == 3: lo = lo[None]
    div = int(spec.get("out_div", 1))
    up = Fn.interpolate(lo[:1, :1], size=(spec["h"] // div, spec["w"] // div), mode="bilinear", align_corners=False)
    return (np.clip(torch.sigmoid(up[0, 0]).cpu().numpy(), 0, 1) * 255).astype(np.uint8)


def main(model_id, out, spec):
    """spec: src, first/count (the DECODED window), w, h, pos/neg (prompt points for window index 0), out_div, and
    init: {"mode": none|preroll|two_pass_reverse, "keep_from": window index of the first kept frame, "warmup": W}.
      none/preroll: prompt at index 0, forward; frames < keep_from (the pre-roll incl. the prompt frame) are NOT written.
      two_pass_reverse (range starts too early for a pre-roll): pass 1 prompt at 0, forward (frames >= W kept);
      pass 2 conditions on pass 1's propagated mask at index W and propagates BACKWARD; frames < W come from pass 2,
      so no kept frame is a prompt-frame output."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    sw0 = swap_mb(); t0 = time.time()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = Sam2VideoModel.from_pretrained(model_id).to(dev, dtype=torch.float32).eval()
    t_load = time.time() - t0
    init = spec.get("init") or {"mode": "none", "keep_from": 0, "warmup": 0}
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    raw = list(frames(spec)); n = len(raw)
    keep = init["keep_from"]
    align = {"first_kept": np.round(align_sig(raw[keep]), 2).tolist() if n > keep else None,
             "last_kept": np.round(align_sig(raw[-1]), 2).tolist() if n else None, "decoded": n, "block": 8}
    xs = [torch.from_numpy(np.asarray(Image.fromarray(f).resize((1024, 1024), Image.BILINEAR))).permute(2, 0, 1) for f in raw]
    del raw
    pix = ((torch.stack(xs).float() / 255 - mean) / std).to(dev); del xs
    proc = Sam2VideoProcessor.__new__(Sam2VideoProcessor); proc.point_pad_value = -10; proc.target_size = 1024

    def session():
        return Sam2VideoInferenceSession(video=pix, video_height=spec["h"], video_width=spec["w"], inference_device=dev,
                                         video_storage_device=dev, inference_state_device=dev, dtype=torch.float32)
    pos, neg = spec["pos"], spec["neg"]
    probs, source = {}, {}
    t1 = time.time()
    with torch.inference_mode():
        sess = session()
        if spec.get("seed_mask"):                   # crop refinement: seed with the full-frame run's mask (crop coords)
            seed0 = np.asarray(Image.open(spec["seed_mask"]).convert("L")) > 127
            proc.add_inputs_to_inference_session(inference_session=sess, frame_idx=0, obj_ids=1, input_masks=seed0.astype(np.float32))
        else:
            proc.add_inputs_to_inference_session(inference_session=sess, frame_idx=0, obj_ids=1,
                                                 input_points=[[pos + neg]], input_labels=[[[1] * len(pos) + [0] * len(neg)]])
        model(inference_session=sess, frame_idx=0)
        for o in model.propagate_in_video_iterator(sess):
            probs[o.frame_idx] = _prob(o, spec); source[o.frame_idx] = "prompt" if o.frame_idx == 0 else "pass1_forward"
        if init["mode"] == "two_pass_reverse":
            W = init["warmup"]
            seed = probs[W] > 127
            sess2 = session()
            proc.add_inputs_to_inference_session(inference_session=sess2, frame_idx=W, obj_ids=1, input_masks=seed.astype(np.float32))
            model(inference_session=sess2, frame_idx=W)
            for o in model.propagate_in_video_iterator(sess2, start_frame_idx=W, reverse=True, max_frame_num_to_track=W):
                if o.frame_idx < W:
                    probs[o.frame_idx] = _prob(o, spec); source[o.frame_idx] = "pass2_reverse"
            keep = 0
    k = 0
    for idx in sorted(probs):
        if idx < keep:
            continue
        Image.fromarray(probs[idx]).save(out / f"f_{spec['first'] + idx:04d}.png"); k += 1
    t_inf = time.time() - t1
    rec = {"model": model_id, "device": dev, "torch": torch.__version__, "transformers": transformers.__version__, "frames": n, "masks": k,
           "load_s": round(t_load, 2), "infer_s": round(t_inf, 2), "s_per_frame": round(t_inf / max(k, 1), 3),
           "init": init, "frame_source": {str(spec["first"] + i): source[i] for i in sorted(source) if i >= keep},
           "alignment_sig": align,
           "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1),
           "mps_driver_mb": round(torch.mps.driver_allocated_memory() / 1e6, 1) if dev == "mps" else None,
           "swap_mb_before": sw0, "swap_mb_after": swap_mb(), "spec": spec}
    (out / "run.json").write_text(json.dumps(rec, indent=1)); print(json.dumps({k_: v for k_, v in rec.items() if k_ not in ("spec", "frame_source")}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], json.loads(Path(sys.argv[3]).read_text()))
