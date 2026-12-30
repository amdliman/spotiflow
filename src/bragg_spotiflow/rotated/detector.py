"""The center detector with the trained flow head of Spotiflow, and the flow objective of all further-trained systems.

The set detector of Round B dropped both Spotiflow heads. Here only the heatmap head goes. The flow head stays on the
finest unprojected features, as in Spotiflow, and is trained on. It is evaluated once per image.

.. code-block:: python

    model = CenterDetector(s.centers, "ordinary", 0, shared_state)
    features, flow = model.encode(x, angle)                # (B, cells, 128), (B, 3, 256, 256) as z', y', x'
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F

from bragg_spotiflow.round5.predict import detector_model
from bragg_spotiflow.roundb.setmodel import SetDetector
from bragg_spotiflow.roundb.settings import RoundB


class CenterDetector(SetDetector):
    """U-Net, angle conditioning and flow head of the shared Spotiflow with a new center decoder.

    .. code-block:: python

        CenterDetector(s.centers, "advanced", 1, load_state(s, "shared", 1)["model"])
    """

    def __init__(self, b: RoundB, arm: str, seed: int, encoder_state: Mapping[str, torch.Tensor]) -> None:
        super().__init__(b, arm, seed, encoder_state)
        donor = detector_model(b.a, seed)
        donor.load_state_dict(encoder_state)
        self.image.net._flow = donor.net._flow

    def encode(self, x: torch.Tensor, angle: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Decoder features ``(B, cells, C)`` and the normalized flow ``(B, 3, H, W)`` from one pass of the U-Net."""
        pyramid = self.image._unet(x, self.image.condition(angle, None))
        levels = [enter(f).flatten(2) for enter, f in zip(self.enter, pyramid, strict=False)]
        flow = F.normalize(self.image.net._flow(pyramid[0]), dim=1)             # as in the forward pass of Spotiflow
        return torch.cat(levels, dim=2).transpose(1, 2).contiguous(), flow


def flow_loss(flow: torch.Tensor, batch: Mapping[str, torch.Tensor], entries: float, cfg: Mapping[str, Any]
              ) -> torch.Tensor:
    """L1 flow error over the valid pixels, with more weight where the *target* heatmap reaches the threshold.

    ``sum(V w |pred - target|) / entries`` with ``w = 1 + pos_weight [Y >= positive_threshold]``; ``entries`` counts
    the valid values of the whole effective batch. The native loss also raised the weight where the predicted heatmap
    was high. The center detectors predict none, so all four further-trained systems use the target alone.

    .. code-block:: python

        flow_loss(flow, batch, denominators(batch, 4)["flow"], s.v2["loss"])
    """
    if not entries > 0:
        return flow.sum() * 0.0                                                 # a zero that still has a gradient
    near = (batch["heatmap_lv0"] >= float(cfg["positive_threshold"])).to(flow.dtype)
    weight = batch["valid_lv0"].to(flow.dtype) * (1.0 + float(cfg["pos_weight"]) * near)
    return ((flow - batch["flow"].to(flow.dtype)).abs() * weight).sum() / entries


__all__ = ["CenterDetector", "flow_loss"]
