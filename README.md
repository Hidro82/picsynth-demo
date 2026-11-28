# PicSynth

Layout-conditioned microscopy image synthesis with a SPADE generator,
a pix2pix baseline and input-representation ablations.

## Installation

Python 3.12 or later:

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -e ".[train,test]"
```

For GPU training, install a suitable PyTorch build in this environment.

## Demo

```powershell
.venv/Scripts/python.exe -m picsynth prepare examples/demo/dataset.yaml --out work/demo_prepared
.venv/Scripts/python.exe -m picsynth train --recipe recipes/demo.yaml --manifest work/demo_prepared/manifest.json --out work/demo_model --device cpu
```

The training command prints the planned run. Add `--execute` to start it and
select `--device cuda` for GPU training. VGG perceptual training downloads
ImageNet weights through torchvision if they are not cached.

The dataset contains 432 microscope images of one chip: four orientations and
three illumination settings, split into 360 training and 72 validation images.
Lighting views of each position stay in the same split; nearby views can overlap.
The GDS uses solid rectangles for grating regions and omits grating parameters.
Metallization is absent because the available metallized layouts are not released.
Trained generator weights are not included. This demo does not reproduce the
paper's quantitative results.

For a smaller preparation run, use `examples/demo/dataset_tiny.yaml` with a
separate output directory. Recipes for the model variants are in `recipes/`.

## Tests

```powershell
.venv/Scripts/python.exe -m pytest -q
```

## Licenses

Code, recipes, tests and documentation: [MIT](LICENSE).
Photographs, GDS layout, registration data, annotations and previews in
`examples/demo/`: [CC BY 4.0](LICENSE-DATA).

Third-party dependencies and separately downloaded pretrained weights retain
their own terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
