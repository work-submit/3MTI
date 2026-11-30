"""Aligned-IR brightness-mask fusion; SR loss is defined by the trainer."""
import math
import torch
from torch import nn
import torch.nn.functional as F


def _mean(x):
    return x.flatten(1).mean(1)


def _y_cb_cr(x):
    r, g, b = x[:, :1], x[:, 1:2], x[:, 2:3]
    return (0.299*r+0.587*g+0.114*b,
            -0.169*r-0.331*g+0.5*b+128/255,
            0.5*r-0.419*g-0.081*b+128/255)


class FusionLossWithoutTarget(nn.Module):
    """Hard brightness mask, full-resolution losses, no fused teacher.
    
    Inputs default to [-1,1]. aligned_ir MUST be pixel-aligned with image.
    lpips_model must be frozen LPIPS(spatial=True), accepting [-1,1] RGB.
    References/masks are detached; gradients flow through fused and LPIPS.
    Negative samples retain RGB identity reconstruction.
    """
    def __init__(self, rgb_l2_weight=1.0, ir_l2_weight=10.0, intensity_weight=1.0,
                 lpips_weight=1.0, color_weight=1.0, identity_weight=1.0):
        super().__init__()
        self.weights = dict(rgb_l2=rgb_l2_weight, ir_l2=ir_l2_weight,
            intensity=intensity_weight, lpips=lpips_weight,
            color=color_weight, identity=identity_weight)
        if any(not math.isfinite(v) or v < 0 for v in self.weights.values()):
            raise ValueError("Weights must be finite and nonnegative")

    def forward(self, fused, image, aligned_ir, lpips_model=None,
                is_positive=None, input_range="minus_one_one", return_maps=False):
        if (fused.ndim != 4 or fused.shape[1] != 3 or fused.shape != image.shape
                or fused.shape[0] == 0):
            raise ValueError("fused/image must have identical nonempty [B,3,H,W] shapes")
        if (aligned_ir.ndim != 4 or aligned_ir.shape[1] not in (1,3)
                or aligned_ir.shape[0] != fused.shape[0]
                or aligned_ir.shape[-2:] != fused.shape[-2:]):
            raise ValueError("aligned_ir must be [B,1/3,H,W] on the RGB pixel grid")
        if image.device != fused.device or aligned_ir.device != fused.device:
            raise ValueError("Input devices must agree")
        if input_range not in ("minus_one_one", "zero_one"):
            raise ValueError("Unknown input range")
        b = fused.shape[0]
        pos = torch.ones(b, device=fused.device, dtype=torch.bool) if is_positive is None else torch.as_tensor(is_positive, device=fused.device, dtype=torch.bool)
        if pos.shape != (b,):
            raise ValueError("is_positive must contain one flag per sample")
        with torch.autocast(device_type=fused.device.type, enabled=False):
            f, v, t = fused.float(), image.detach().float(), aligned_ir.detach().float()
            if input_range == "minus_one_one":
                f, v, t = (f+1)/2, (v+1)/2, (t+1)/2
            yf, cbf, crf = _y_cb_cr(f)
            yv, cbv, crv = _y_cb_cr(v)
            yt = t if t.shape[1] == 1 else _y_cb_cr(t)[0]
            mask = (yt > yv).float().detach()  # ties belong to RGB
            pm = pos.float().view(b,1,1,1)
            ir_mask = mask*pm
            visible_mask = (1-mask)*pm
            rgb_l2 = _mean(visible_mask*(f-v).square())
            # A single-channel IR is broadcast to R/G/B for pixel fidelity.
            # A three-channel reference is compared channel by channel.
            ir_rgb = t.expand(-1, 3, -1, -1) if t.shape[1] == 1 else t
            ir_l2 = _mean(ir_mask*(f-ir_rgb).square())
            perceptual = f.new_zeros(b)
            # Skip IR-only positive samples: their RGB perceptual weight is zero.
            active = pos & (visible_mask.flatten(1).sum(1) > 0)
            if self.weights["lpips"] > 0 and active.any():
                if lpips_model is None:
                    raise ValueError("Provide a frozen spatial LPIPS model")
                # Match LPIPS backbone dtype, while pixel losses stay float32.
                parameter = next(lpips_model.parameters(), None)
                dtype = parameter.dtype if parameter is not None else torch.float32
                distance = lpips_model((2*f[active]-1).to(dtype),
                                       (2*v[active]-1).to(dtype)).float()
                if (distance.ndim != 4 or distance.shape[:2] != (int(active.sum()),1)
                        or distance.shape[-2]*distance.shape[-1] <= 1):
                    raise ValueError("LPIPS must return a spatial [B,1,h,w] map; use spatial=True")
                if distance.shape[-2:] != fused.shape[-2:]:
                    distance = F.interpolate(distance, size=fused.shape[-2:],
                                             mode="bilinear", align_corners=False)
                perceptual[active] = _mean(distance*visible_mask[active])
            output = dict(rgb_l2=rgb_l2.mean(), ir_l2=ir_l2.mean(),
                luminance_l2=(rgb_l2+ir_l2).mean(),
                intensity=_mean(ir_mask*(yf-yt).abs()).mean(),
                lpips=perceptual.mean(),
                color=(_mean((cbf-cbv).abs()+(crf-crv).abs())*pos).mean(),
                identity=(_mean((f-v).abs())*(~pos)).mean())
            output["loss"] = sum(self.weights[k]*output[k] for k in self.weights)
            output["brightness_ir_weight"] = _mean(mask)[pos].mean() if pos.any() else f.new_zeros(())
            output["positive_fraction"] = pos.float().mean()
            if return_maps:
                output["brightness_mask"] = mask
            return output

