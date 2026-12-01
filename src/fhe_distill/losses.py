"""Distillation losses and training-only range penalties."""
import torch
from torch import nn
import torch.nn.functional as F
from fhe_xinet.activations import Polynomial, AESPAHerPN
from .curriculum import activation_sites


class PerceptualStyle(nn.Module):
    indices = (3, 8, 17, 22, 26, 35)

    def __init__(self, style_image, device):
        super().__init__()
        from torchvision.models import VGG19_Weights, vgg19
        self.features = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:36].to(device).eval()
        self.features.requires_grad_(False)
        self.register_buffer("mean", style_image.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", style_image.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        with torch.no_grad():
            for i, feature in self.layers(style_image).items():
                self.register_buffer(f"gram_{i}", self.gram(feature))

    @staticmethod
    def gram(x):
        features = x.flatten(2)
        return (features @ features.transpose(1, 2)) / features.shape[2]

    def layers(self, image):
        x = (image.flip((1,)) / 255 - self.mean) / self.std
        result = {}
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.indices:
                result[i] = x
        return result

    def forward(self, x, output):
        with torch.no_grad():
            content = self.layers(x)[26]
        generated = self.layers(output)
        style = torch.stack([(self.gram(v) - getattr(self, f"gram_{i}")).square().mean()
                             for i, v in generated.items()]).mean()
        return F.mse_loss(generated[26], content), style


def loss_terms(x, student_output, teacher_output, perceptual):
    logits, features = student_output
    image = logits.sigmoid() * 255
    terms = {}
    if teacher_output is not None:
        target, target_features = teacher_output
        terms["image"] = F.l1_loss(image / 255, target / 255)
        terms["feature"] = torch.stack([
            F.mse_loss(a, b) / (b.square().mean() + 1e-6)
            for a, b in zip(features, target_features)
        ]).mean()
    if perceptual is not None:
        terms["content"], terms["style"] = perceptual(x, image)
    return terms


def pixel_objective(prediction, target):
    """Direct regression on unclipped normalized pixels, including outliers."""
    mse = F.mse_loss(prediction, target)
    l1 = F.l1_loss(prediction, target)
    return mse + 0.25*l1, {"mse": mse, "l1": l1}


class TeacherOutputLoss(nn.Module):
    """Training-only supervision of raw normalized BGR teacher outputs.

    VGG is frozen, but its prediction branch retains gradients to the student.
    Neither branch clips pixels. Feature and Gram targets come from T(x), not
    the input face or a separate style painting. No module is added to students.
    """

    indices = (3, 8, 17, 26)  # VGG19 relu1_2, relu2_2, relu3_4, relu4_4

    def __init__(self, *, perceptual_weight=0., gram_weight=0., edge_weight=0.,
                 features=None):
        super().__init__()
        self.weights = dict(perceptual=perceptual_weight, gram=gram_weight, edge=edge_weight)
        if perceptual_weight or gram_weight:
            if features is None:
                from torchvision.models import VGG19_Weights, vgg19
                features = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:27]
            self.features = features.eval().requires_grad_(False)
        else:
            self.features = None
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        k = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]) / 8
        self.register_buffer('sobel', torch.stack((k, k.T))[:, None].repeat(3, 1, 1, 1))

    def layers(self, normalized_bgr):
        rgb = normalized_bgr.flip((1,)).add(1).mul(.5)
        x = (rgb-self.mean)/self.std
        outputs = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.indices:
                outputs.append(x)
        return outputs

    @staticmethod
    def gram(value):
        b, c, h, w = value.shape
        flat = value.reshape(b, c, h*w)
        return (flat @ flat.transpose(1, 2)) / (c*h*w)

    def per_image(self, prediction, target):
        terms = {}
        if self.features is not None:
            predicted = self.layers(prediction)
            with torch.no_grad():
                expected = self.layers(target)
            if self.weights['perceptual']:
                terms['perceptual'] = torch.stack([
                    (p-t).square().flatten(1).mean(1) for p, t in zip(predicted, expected)
                ]).mean(0)
            if self.weights['gram']:
                terms['gram'] = torch.stack([
                    (self.gram(p)-self.gram(t)).square().flatten(1).mean(1)
                    for p, t in zip(predicted, expected)
                ]).mean(0)
        if self.weights['edge']:
            p = F.conv2d((prediction+1)*.5, self.sobel, groups=3)
            with torch.no_grad():
                t = F.conv2d((target+1)*.5, self.sobel, groups=3)
            terms['edge'] = (p-t).abs().flatten(1).mean(1)
        return terms

    def forward(self, prediction, target):
        terms = {k: v.mean() for k, v in self.per_image(prediction, target).items()}
        total = sum((self.weights[k]*v for k, v in terms.items()), prediction.new_zeros(()))
        return total, terms


def penalized(model, x, soft_bound=2., peak_bound=4.):
    soft, peak, handles = [], [], []
    def collect(module, args, output):
        for value in (args[0], output):
            absolute = value.abs()
            soft.append(F.relu(absolute-soft_bound).square().mean())
            peak.append(F.relu(absolute.flatten(1).amax(1)-peak_bound).square().mean())
    for _,layer in activation_sites(model):
        handles.append(layer.register_forward_hook(collect))
    try:
        output = model(x)
    finally:
        for handle in handles:
            handle.remove()
    return output, torch.stack(soft).mean(), torch.stack(peak).mean()
