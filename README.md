# Lifting Layers

Lifting Layers is a research software project of the [Center for Digital Humanities at Princeton](https://cdh.princeton.edu/) (CDH), in partnership with Paize Keulemans (East Asian Studies) and the Princeton University Art Museum. It is under active development; the research partnership runs November 2 – December 16, 2026.

## Why

A 19th-century Japanese colour woodblock print (*ukiyo-e*) is built from successive printing passes: a printer inks one carved block, presses paper onto it, and repeats with the next. Only the finished stack survives, and in it one colour may run across bodies, garments, and landscape. Inks are semi-transparent and overprint each other, and gradients (*bokashi*) are made by wiping ink unevenly, so a photograph of a print does not show the individual layers directly. Paper, fading, and digitization differences make matters harder: two copies of the same design can look very different.

The goal of this project is to recover and explore this layered structure from existing high-resolution museum scans. We treat the task as *color-layer decomposition*, not simple color clustering: estimating where, how strongly, and in what shape each ink contributes to the image. A computational layer is not necessarily one printing pass or one woodblock, and this tool does not claim to reconstruct how a print was made. Its aim is to give researchers and students a way to look at prints as layered color systems, as a research aid and a teaching resource.

## How

We build a lightweight Python package that loads a print image, cleans it, and decomposes it into a small number of color layers. We will compare a hard-segmentation baseline (Lab k-means) with soft decompositions that can represent overprinting and gradients (such as RGBXY geometry and palette-guided subtractive unmixing), drawing on published work including Terai et al. (2004), Tan et al. (2016, 2018), and Wan et al. (2019). Evaluation uses sources where printing passes are independently documented (for example, the Smithsonian's Tokuno Gift progressive proofs) and prints with layer counts determined by the project's art historians.

The first version is a [marimo](https://marimo.io/) notebook, exported as HTML + WebAssembly and hosted on GitHub Pages, so it runs in a browser with no installation and no uploads: images stay on the user's computer. A user drags in a print, chooses a few options such as the number of layers, runs the decomposition, and inspects the result in a viewer that turns layers on and off and changes their opacity. Exporting layers to standard editors such as GIMP (e.g. as OpenRaster) is planned once the basic tool works.

## Software design

```mermaid
flowchart LR
    scan["Museum scan<br/>(local image file)"]

    subgraph pkg["Python package: lifting_layers"]
        direction TB
        prep["Preprocess<br/>crop, normalize, filter"]
        decomp["Decompose into layers<br/>Lab k-means baseline<br/>soft / unmixing methods"]
        layerset["LayerSet<br/>colour + per-pixel weight"]
        prep --> decomp --> layerset
    end

    subgraph app["marimo notebook (HTML + WebAssembly, GitHub Pages)"]
        direction TB
        opts["Options<br/>number of layers"]
        viewer["Layer viewer<br/>toggle layers, adjust opacity"]
    end

    scan --> prep
    opts --> decomp
    layerset --> viewer

    layerset -.->|planned| export["Export per print<br/>layer PNGs, .ora, manifest.json"]
    export -.-> editors["GIMP / Krita"]
    pkg -.->|planned| cli["Batch CLI"]
    cli -.-> export
```

Solid lines are the first version; dashed lines are planned. The package is kept separate from the front end so that methods can be tested independently of the notebook.

## Development

This project uses [git-flow-next](https://git-flow.sh/) with the classic preset (`main` and `develop`):

```bash
git flow init --preset=classic
```

Code in this repository is released under the [Apache 2.0 license](LICENSE). Digitized images from museum collections are used for research purposes and are not stored in or republished by this repository.
