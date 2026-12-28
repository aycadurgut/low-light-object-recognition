"""Describe each RGB object with the 2,048 pooled features of ResNet-50."""

import torch
from torchvision.models import resnet50, ResNet50_Weights

WEIGHTS = ResNet50_Weights.IMAGENET1K_V2
LENGTH = 2048


def load_network(device):
    # The last layer predicts ImageNet classes. Identity passes its input through unchanged.
    network = resnet50(weights = WEIGHTS)
    network.fc = torch.nn.Identity()

    # Keep the published weights and the batch normalization statistics fixed.
    return network.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def resnet50_features(network, images, check = False):
    # Global average pooling reduces each feature map to a single number.
    features = network(images)

    if check:
        # Stop before average pooling and the final layer to keep the spatial maps.
        layers = torch.nn.Sequential(*list(network.children())[:-2])
        maps = layers(images)

        # Average the rows and columns ourselves and compare with the network output.
        pooled = maps.mean(dim = (2, 3))
        torch.testing.assert_close(features, pooled, rtol = 1e-4, atol = 1e-5)

    return features.cpu().numpy()
