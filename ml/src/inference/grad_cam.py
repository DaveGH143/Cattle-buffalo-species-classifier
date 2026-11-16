


import torch
import numpy as np

from PIL import Image
from pathlib import Path

from ml.src.data.transforms import get_eval_transforms


def generate_gradcam(predictor, image, image_size=224):
    """
    Generate a Grad-CAM visualization for the predicted class.

    Args:
        predictor: Existing CattlePredictor instance.
        image: PIL Image.
        image_size: Model input image size.

    Returns:
        overlay_image: Original image with Grad-CAM heatmap.
        heatmap_image: Heatmap only.
        predicted_class: Predicted class index.
    """

    model = predictor.model
    device = predictor.device

    # Access the underlying torchvision ResNet50
    resnet = model.model

    # Target the final convolutional block
    target_layer = resnet.layer4[-1]

    activations = []
    gradients = []

    # Capture forward activations
    def forward_hook(module, inputs, output):
        activations.append(output)

        # Capture gradients flowing through this activation
        output.register_hook(
            lambda grad: gradients.append(grad)
        )

    hook = target_layer.register_forward_hook(forward_hook)

    try:
        model.eval()
        model.zero_grad(set_to_none=True)

        # Prepare input using the project's evaluation transforms
        original_image = image.convert("RGB")

        transform = get_eval_transforms(image_size)
        input_tensor = transform(original_image).unsqueeze(0)
        input_tensor = input_tensor.to(device)

        # Forward pass
        logits = model(input_tensor)

        predicted_class = int(logits.argmax(dim=1).item())

        # Backpropagate the predicted class score
        score = logits[0, predicted_class]
        score.backward()

        if not activations or not gradients:
            raise RuntimeError("Grad-CAM activations or gradients missing.")

        activation = activations[0].detach()
        gradient = gradients[0].detach()

        # Global average pooling of gradients
        weights = gradient.mean(dim=(2, 3), keepdim=True)

        # Weighted combination of feature maps
        cam = (weights * activation).sum(dim=1, keepdim=True)

        # ReLU removes negative contributions
        cam = torch.relu(cam)

        # Normalize heatmap
        cam = cam.squeeze().cpu().numpy()

        cam_min = cam.min()
        cam_max = cam.max()

        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        # Convert heatmap to 0-255
        heatmap = Image.fromarray(
            np.uint8(cam * 255)
        ).resize(
            original_image.size,
            Image.Resampling.BILINEAR
        )

        heatmap_array = np.asarray(heatmap, dtype=np.float32) / 255.0

        # Generate a JET-style color heatmap without OpenCV
        red = np.clip(1.5 - np.abs(4 * heatmap_array - 3), 0, 1)
        green = np.clip(1.5 - np.abs(4 * heatmap_array - 2), 0, 1)
        blue = np.clip(1.5 - np.abs(4 * heatmap_array - 1), 0, 1)

        colored_heatmap = np.stack(
            [red, green, blue], axis=-1
        )

        colored_heatmap = Image.fromarray(
            np.uint8(colored_heatmap * 255)
        )

        # Blend heatmap with original image
        overlay = Image.blend(
            original_image,
            colored_heatmap,
            alpha=0.40
        )

        return overlay, colored_heatmap, predicted_class

    finally:
        hook.remove()
        model.zero_grad(set_to_none=True)
