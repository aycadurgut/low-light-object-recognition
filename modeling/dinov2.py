"""Describe each RGB object with the 384 values of the DINOv2 class token."""

import timm
import torch

MODEL = "vit_small_patch14_dinov2.lvd142m"
LENGTH = 384


def load_network(device):
    # Each 224 × 224 crop gives 16 × 16 patches of 14 × 14 pixels.
    # Removing the classifier lets us keep the description of the whole object.
    network = timm.create_model(MODEL, pretrained = True, img_size = 224, num_classes = 0)

    # Keep the published weights fixed. Only the SVM will learn from ExDark.
    return network.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def dinov2_features(network, images, check = False):
    # The first token combines information from all patches into one vector per object.
    features = network(images)

    if check:
        # Compare the output with the first token before the classification head.
        # The remaining tokens describe individual patches.
        tokens = network.forward_features(images)
        torch.testing.assert_close(features, tokens[:, 0], rtol = 1e-4, atol = 1e-5)

    # NumPy stores the rows in the same order as the input crops.
    return features.cpu().numpy()
