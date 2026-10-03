import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image as PILImage


def _last_conv_layer(model: nn.Module) -> nn.Conv2d | None:
    features = getattr(model, "features", None)
    if not isinstance(features, nn.Module):
        return None
    convs = [layer for layer in features.modules() if isinstance(layer, nn.Conv2d)]
    return convs[-1] if convs else None


def generate_gradcam_overlays(
    model: nn.Module,
    inputs: torch.Tensor,
    images: list[PILImage.Image],
) -> tuple[list[list[float]], list[PILImage.Image]] | None:
    """Run a single batched VGG11 forward pass and compute per-image Grad-CAM overlays.

    Returns (probabilities, overlays) or None if the model does not expose conv features
    (for example, mocked models in tests or ONNX runtime wrappers).
    """
    if not isinstance(model, nn.Module):
        return None
    target_layer = _last_conv_layer(model)
    if target_layer is None:
        return None

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def _save_activations(_module, _inp, output):
        activations.append(output)

    def _save_gradients(_module, _grad_in, grad_out):
        gradients.append(grad_out[0])

    fwd_handle = target_layer.register_forward_hook(_save_activations)
    bwd_handle = target_layer.register_full_backward_hook(_save_gradients)
    try:
        with torch.enable_grad():
            batch_input = inputs.detach().clone().requires_grad_(True)
            model.zero_grad(set_to_none=True)
            logits = model(batch_input)
            probs = logits.detach().softmax(dim=1).tolist()

            top_indices = logits.argmax(dim=1)
            selected = logits[torch.arange(logits.size(0), device=logits.device), top_indices]
            selected.sum().backward()

        act = activations[0].detach()
        grad = gradients[0].detach()
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cams = torch.relu((weights * act).sum(dim=1)).cpu().numpy()

        overlays = [
            _blend_cam(image, cam)
            for image, cam in zip(images, cams, strict=True)
        ]
        return probs, overlays
    finally:
        fwd_handle.remove()
        bwd_handle.remove()
        model.zero_grad(set_to_none=True)


def _blend_cam(image: PILImage.Image, cam: np.ndarray, alpha: float = 0.42) -> PILImage.Image:
    base_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    max_val = float(cam.max())
    norm = (cam / max_val) if max_val > 1e-8 else np.zeros_like(cam)
    heat_u8 = np.uint8(np.clip(norm * 255.0, 0, 255))
    resized = cv2.resize(heat_u8, (base_rgb.shape[1], base_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    colored_bgr = cv2.applyColorMap(resized, cv2.COLORMAP_TURBO)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    blended = np.uint8(np.clip((1.0 - alpha) * base_rgb + alpha * colored_rgb, 0, 255))
    return PILImage.fromarray(blended)
