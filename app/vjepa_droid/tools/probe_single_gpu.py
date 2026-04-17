import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from app.vjepa_droid.droid import init_data
from app.vjepa_droid.transforms import make_transforms
from app.vjepa_droid.utils import init_video_model


def measure_config(
    dataset_csv,
    batch_size,
    num_workers,
    prefetch_factor,
    video_reader_threads,
    device,
    crop_size,
    patch_size,
    frames_per_clip,
    tubelet_size,
    fps,
    iters=5,
):
    transform = make_transforms(
        random_horizontal_flip=False,
        random_resize_aspect_ratio=(1.0, 1.0),
        random_resize_scale=(1.0, 1.0),
        reprob=0.0,
        auto_augment=False,
        motion_shift=False,
        crop_size=crop_size,
    )
    loader, _ = init_data(
        data_path=dataset_csv,
        batch_size=batch_size,
        frames_per_clip=frames_per_clip,
        fps=fps,
        camera_views=["left_mp4_path"],
        transform=transform,
        collator=torch.utils.data.default_collate,
        num_workers=num_workers,
        world_size=1,
        pin_mem=True,
        persistent_workers=True,
        rank=0,
        prefetch_factor=prefetch_factor,
        video_reader_threads=video_reader_threads,
    )

    encoder, predictor = init_video_model(
        device=device,
        patch_size=patch_size,
        max_num_frames=frames_per_clip,
        tubelet_size=tubelet_size,
        model_name="vit_giant_xformers",
        crop_size=crop_size,
        pred_depth=4,
        pred_embed_dim=512,
        pred_num_heads=8,
        pred_is_frame_causal=True,
        use_rope=True,
        use_sdpa=True,
        use_activation_checkpointing=True,
    )

    encoder.eval()
    predictor.eval()

    loader_iter = iter(loader)
    times = []
    for _ in range(iters):
        batch = next(loader_iter)
        clips = batch[0].to(device, non_blocking=True)
        actions = batch[1].to(device, dtype=torch.float, non_blocking=True)
        states = batch[2].to(device, dtype=torch.float, non_blocking=True)
        extrinsics = batch[3].to(device, dtype=torch.float, non_blocking=True)

        start = time.time()
        with torch.no_grad():
            tokens = encoder(
                clips.permute(0, 2, 1, 3, 4).flatten(0, 1).unsqueeze(2).repeat(1, 1, 2, 1, 1)
            )
            tokens = tokens.view(batch_size, frames_per_clip, -1, tokens.size(-1)).flatten(1, 2)
            _ = predictor(tokens, actions, states[:, :-1], extrinsics[:, :-1])
        torch.cuda.synchronize()
        times.append(time.time() - start)

    avg_time = float(np.mean(times))
    return {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "prefetch_factor": prefetch_factor,
        "video_reader_threads": video_reader_threads,
        "avg_iter_sec": avg_time,
        "iters": iters,
    }


def main():
    parser = argparse.ArgumentParser(description="Probe single-GPU settings for DROID.")
    parser.add_argument("--dataset-csv", required=True, help="CSV path listing DROID trajectories.")
    parser.add_argument("--output", required=True, help="JSON output path for best config.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--frames-per-clip", type=int, default=8)
    parser.add_argument("--tubelet-size", type=int, default=2)
    parser.add_argument("--fps", type=int, default=4)
    parser.add_argument("--iters", type=int, default=5)
    args = parser.parse_args()

    device = torch.device(args.device)

    batch_sizes = [2, 4, 6, 8]
    worker_counts = [2, 4, 8]
    prefetch_factors = [2, 4]
    reader_threads = [1, 2, 4, 8]

    results = []
    for batch_size in batch_sizes:
        for num_workers in worker_counts:
            for prefetch_factor in prefetch_factors:
                for video_reader_threads in reader_threads:
                    try:
                        result = measure_config(
                            args.dataset_csv,
                            batch_size,
                            num_workers,
                            prefetch_factor,
                            video_reader_threads,
                            device,
                            args.crop_size,
                            args.patch_size,
                            args.frames_per_clip,
                            args.tubelet_size,
                            args.fps,
                            iters=args.iters,
                        )
                        results.append(result)
                        print("OK", result)
                    except Exception as e:
                        print("FAIL", batch_size, num_workers, prefetch_factor, video_reader_threads, e)

    if not results:
        raise RuntimeError("No valid configuration succeeded.")

    best = min(results, key=lambda r: r["avg_iter_sec"])
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({"best": best, "results": results}, f, indent=2)
    print(f"Best config saved to {output_path}: {best}")


if __name__ == "__main__":
    main()
