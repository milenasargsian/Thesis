"""UniGaze (WACV 2026) - https://github.com/ut-vision/UniGaze

Runs on the same normalised face patch as ETH-XGaze (focal 960, distance 600 mm, 224 x 224,
ImageNet scaling, RGB), which matches UniGaze's own video script. Variant via UNIGAZE_VARIANT:
    unigaze_b16_joint    (default, ViT-B, ~87 M weights, usable on CPU)
    unigaze_h14_cross_X  (ViT-H, ~630 M weights, the mentor's model; GPU recommended)
"""
import os

import numpy as np

from .base import Extractor, ModelInfo

VARIANT = os.environ.get("UNIGAZE_VARIANT", "unigaze_b16_joint")

INFO = ModelInfo(
    key="unigaze", name=f"UniGaze ({VARIANT.removeprefix('unigaze_')})", color="#0072B2", kind="angles",
    method="Vision transformer pre-trained with MAE on large face data, then trained for gaze",
    trained_on="joint: several gaze datasets incl. MPIIFaceGaze; cross_X: ETH-XGaze only",
    repo="https://github.com/ut-vision/UniGaze", licence="ModelGo MG-NC-RAI-2.0 (non-commercial)",
)


class UniGaze(Extractor):
    info = INFO

    def __init__(self, shared):
        import torch
        import unigaze
        self.torch, self.shared = torch, shared
        self.device = shared.device if (shared.device == "cpu" or torch.cuda.is_available()) else "cpu"
        self.net = unigaze.load(VARIANT, device=self.device)
        self.tf = None

    def extract(self, ctx):
        from ptgaze.common.gaze import denormalize_gaze_vector, gaze_angles_to_vector, gaze_vector_to_angles
        from ptgaze.transforms import _create_ethxgaze_transform     # private in ptgaze 0.3.0: keep the pin
        f = ctx.face
        if f is None or getattr(f, "normalized_image", None) is None:
            return None
        if self.tf is None:
            self.tf = _create_ethxgaze_transform(self.shared.backbone.cfg)
        x = self.tf(f.normalized_image).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            pred = self.net(x)["pred_gaze"][0].cpu().numpy()           # (pitch, yaw) in normalised space
        vec = denormalize_gaze_vector(gaze_angles_to_vector(pred), f.normalizing_rot)
        return gaze_vector_to_angles(np.asarray(vec, float))           # camera (pitch, yaw)

    def shared_ms(self, ctx):
        return ctx.face_ms
