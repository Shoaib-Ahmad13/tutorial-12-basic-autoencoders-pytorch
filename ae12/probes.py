"""Non-digit test images, used to check whether an autoencoder has learned what digits look like or just copies pixels.

An autoencoder with a real bottleneck can only reconstruct images that resemble its training data (digits); anything else
is turned into something digit-like. A model that reconstructs random noise or shapes perfectly is close to an identity
function.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageDraw


def random_noise(n: int = 200, seed: int = 0) -> torch.Tensor:
    return torch.rand(n, 1, 28, 28, generator=torch.Generator().manual_seed(seed))


def shapes(n: int = 200, seed: int = 0) -> torch.Tensor:
    """White rectangles, ellipses, crosses and triangles on a black background."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        img = Image.new("L", (28, 28), 0)
        d = ImageDraw.Draw(img)
        x0, y0 = rng.integers(2, 10, 2)
        x1, y1 = rng.integers(16, 26, 2)
        kind = i % 4
        if kind == 0:
            d.rectangle([x0, y0, x1, y1], outline=255, width=2)
        elif kind == 1:
            d.ellipse([x0, y0, x1, y1], fill=255)
        elif kind == 2:
            d.line([x0, y0, x1, y1], fill=255, width=3); d.line([x0, y1, x1, y0], fill=255, width=3)
        else:
            d.polygon([(x0, y1), (x1, y1), ((x0 + x1) // 2, y0)], outline=255, width=2)
        out.append(np.asarray(img, dtype=np.float32) / 255.0)
    return torch.tensor(np.stack(out)).unsqueeze(1)


def inverted(X: torch.Tensor) -> torch.Tensor:
    """Black digits on a white background — the opposite of everything seen in training."""
    return 1.0 - X


def probe_sets(X_test: torch.Tensor) -> dict[str, torch.Tensor]:
    return {"random noise": random_noise(), "shapes": shapes(), "inverted digits": inverted(X_test[:200])}
