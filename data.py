"""Active geometric RandAugment operations from the supplied script.
Source references retained from original: https://github.com/google-research/uda
and https://github.com/tensorflow/tpu (official EfficientNet autoaugment).
Verify upstream license/attribution before public redistribution.
"""
import random
from PIL import Image
from torchvision import transforms, datasets
from torch.utils.data import DataLoader

def ShearX(img, v):  # [-0.3, 0.3]
    assert -0.3 <= v <= 0.3
    if random.random() > 0.5:
        v = -v
    return img.transform(img.size, Image.Transform.AFFINE, (1, v, 0, 0, 1, 0))


def ShearY(img, v):  # [-0.3, 0.3]
    assert -0.3 <= v <= 0.3
    if random.random() > 0.5:
        v = -v
    return img.transform(img.size, Image.Transform.AFFINE, (1, 0, 0, v, 1, 0))
def TranslateXabs(img, v):  # [-150, 150] => percentage: [-0.45, 0.45]
    assert 0 <= v
    if random.random() > 0.5:
        v = -v
    return img.transform(img.size, Image.Transform.AFFINE, (1, 0, v, 0, 1, 0))

def TranslateYabs(img, v):  # [-150, 150] => percentage: [-0.45, 0.45]
    assert 0 <= v
    if random.random() > 0.5:
        v = -v
    return img.transform(img.size, Image.Transform.AFFINE, (1, 0, 0, 0, 1, v))


def Rotate(img, v):  # [-30, 30]
    assert -30 <= v <= 30
    if random.random() > 0.5:
        v = -v
    return img.rotate(v)

def augment_list():
    return [(Rotate, 0, 30), (ShearX, 0., 0.3), (ShearY, 0., 0.3), (TranslateXabs, 0., 100), (TranslateYabs, 0., 100)]

class RandAugment(object):
    def __init__(self, n, m):
        self.n = n
        self.m = m      # [0, 30]
        self.augment_list = augment_list()

    def __call__(self, img):
        ops = random.choices(self.augment_list, k=self.n)

        for op, minval, maxval in ops:
            val = (float(self.m) / 30) * float(maxval - minval) + minval
            img = op(img, val)
        return img

def make_loader(path, training=False, batch_size=8, corruption=None):
    ops = [transforms.Resize((100, 100))]
    if training:
        ops += [RandAugment(3, 2), transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomHorizontalFlip(p=0.5), transforms.RandomRotation((-15, 15))]
    if corruption is not None:
        if training:
            raise ValueError("Corruption is supported only during evaluation in this release.")
        ops.append(corruption)
    ops.append(transforms.ToTensor())
    dataset = datasets.ImageFolder(path, transform=transforms.Compose(ops))
    if dataset.classes != ['0', '1', '2', '3', '4']:
        raise ValueError(f'Expected IGA directories 0–4, found {dataset.classes}')
    return DataLoader(dataset, batch_size=batch_size, shuffle=training)
