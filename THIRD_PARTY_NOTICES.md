# Third-party notices

## Methods

- Park et al., *Semantic Image Synthesis with Spatially-Adaptive Normalization*,
  CVPR 2019: https://nvlabs.github.io/SPADE/
- Isola et al., *Image-to-Image Translation with Conditional Adversarial Networks*,
  CVPR 2017: https://phillipi.github.io/pix2pix/

The official [SPADE implementation](https://github.com/NVlabs/SPADE/blob/fecacc920c1367a038995c45a39c15f6521ca64f/LICENSE.md)
uses CC BY-NC-SA 4.0. The official
[pix2pix implementation](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/2a7afba2895d52556dd5dfe07e8555ef657ced6f/LICENSE)
uses BSD terms and includes upstream notices. These source trees are not bundled.

## Dependencies

Dependencies are installed separately and retain their own licenses.

| Package | License |
| --- | --- |
| NumPy | BSD-3-Clause and additional notices |
| Pillow | MIT-CMU |
| opencv-python-headless | Apache-2.0 |
| gdstk | Boost Software License 1.0 |
| PyYAML | MIT |
| PyTorch | BSD-3-Clause |
| torchvision | BSD |

See the installed distributions for component-specific notices.

## Pretrained weights

Perceptual training uses torchvision's `VGG16_Weights.IMAGENET1K_V1`
(`vgg16-397923af.pth`), downloaded separately. These weights are not bundled.
The [torchvision pretrained-model notice](https://github.com/pytorch/vision/blob/6da25ff876100d36f23472f5762d5f306c47d735/README.md)
distinguishes the software license from the terms of pretrained models and datasets.
The project's MIT and CC BY 4.0 licenses do not apply to those weights.
VGG16 is used only to compute the training loss and is not included in the
generator's inference model or saved generator checkpoints.
