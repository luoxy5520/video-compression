"""Generate one 81-frame Wan2.1 video with latent-ranked symmetric token allocation."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from predictor81 import Predictor
from frozen_helpers import sdpa
from stage_policy import StagePolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wan-checkpoint", required=True)
    parser.add_argument("--predictor", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--steps", type=int, choices=(20, 30, 50), default=20)
    parser.add_argument("--active", type=float, choices=(.15, .20, .30), default=.30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from wan.configs import WAN_CONFIGS
    from wan.modules import model as wan_model
    from wan.text2video import WanT2V
    from wan.utils.utils import cache_video

    if args.output.exists():
        parser.error("Choose a new output file")
    checkpoint = torch.load(args.predictor, map_location="cuda", weights_only=True)
    net = Predictor().cuda().eval()
    net.load_state_dict(checkpoint["model"])
    pipe = WanT2V(WAN_CONFIGS["t2v-1.3B"], args.wan_checkpoint)
    spec = dict(n=args.steps, mode="fixed", arm="pure", mechanism="clean",
                warmup=.25, period=3, active=args.active, gamma=1.)
    trajectory = StagePolicy(pipe.model, spec, {})
    trajectory.predictor = net, checkpoint["center"], checkpoint["scale"]
    with torch.inference_mode(), ExitStack() as stack:
        stack.enter_context(patch.object(wan_model, "flash_attention", sdpa))
        trajectory.install(stack)
        frames = pipe.generate(args.prompt, size=(832, 480), frame_num=81, shift=8,
                               sample_solver="unipc", sampling_steps=args.steps,
                               guide_scale=6., seed=args.seed, offload_model=True)
    torch.cuda.synchronize()
    trajectory.prediction_audit()
    assert len(trajectory.events) == args.steps
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cache_video(tensor=frames[None], save_file=str(args.output), fps=16,
                nrow=1, normalize=True, value_range=(-1, 1))
    if not args.output.is_file() or not args.output.stat().st_size:
        raise RuntimeError("Video export failed")


if __name__ == "__main__":
    main()
