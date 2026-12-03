"""Optional evaluation-only corruption adapter for the supplied local backend.

The original corrupt.py gates each operation by probability and calls its
ImageNet-C function at the default severity of 1. This adapter permits one
operation per run and logs the realized number of corrupted samples. It is a
new evaluation entry point, not a verified reconstruction of Table VIII.
"""
import importlib
import random
import numpy as np

CORRUPTIONS = (
    'gaussian_noise', 'shot_noise', 'impulse_noise', 'speckle_noise',
    'gaussian_blur', 'glass_blur', 'defocus_blur', 'zoom_blur', 'motion_blur',
)

class RandomCorruption:
    def __init__(self, name, probability=0.5, severity=1, seed=1):
        if name not in CORRUPTIONS or not 0 <= probability <= 1 or severity not in range(1, 6):
            raise ValueError('Invalid corruption name, probability or severity')
        try:
            backend = importlib.import_module('imagenetC')
        except ImportError as exc:
            raise ImportError('Optional local imagenetC.py backend required; see README.') from exc
        self.operation = getattr(backend, name)
        self.probability = probability
        self.severity = severity
        self.rng = random.Random(seed)
        np.random.seed(seed)
        self.applied = 0

    def __call__(self, image):
        if self.rng.random() < self.probability:
            self.applied += 1
            return self.operation(image, severity=self.severity)
        return image
