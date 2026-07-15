"""OpenCLIP wrapper producing L2-normalized embeddings.

Text and images are encoded into the same 512-d space (ViT-B/32), so cosine
similarity — a plain inner product after normalization — measures cross-modal
relevance. One class serves both bulk corpus embedding (GPU, batched) and
single-query encoding at serving time (CPU is fine: ~50 ms per query).
"""

import numpy as np
import torch


class ClipEmbedder:
    def __init__(self, model_name="ViT-B-32", pretrained="laion2b_s34b_b79k", device=None):
        import open_clip  # deferred: heavy import

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model.eval().to(self.device)
        self.tokenizer = open_clip.get_tokenizer(model_name)

    @torch.no_grad()
    def encode_text(self, text: str) -> np.ndarray:
        tokens = self.tokenizer([text]).to(self.device)
        feat = self.model.encode_text(tokens)
        feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.cpu().numpy().astype(np.float32)[0]

    @torch.no_grad()
    def encode_image(self, pil_image) -> np.ndarray:
        x = self.preprocess(pil_image.convert("RGB")).unsqueeze(0).to(self.device)
        feat = self.model.encode_image(x)
        feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.cpu().numpy().astype(np.float32)[0]

    @torch.no_grad()
    def encode_image_batch(self, batch_tensor: torch.Tensor) -> np.ndarray:
        """batch_tensor: (B,3,H,W) already preprocessed — used for corpus embedding."""
        feat = self.model.encode_image(batch_tensor.to(self.device))
        feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.cpu().numpy().astype(np.float32)
