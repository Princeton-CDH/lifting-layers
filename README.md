# Lifting Layers

Lifting Layers is a research software project of the [Center for Digital Humanities at Princeton](https://cdh.princeton.edu/) (CDH), in partnership with Paize Keulemans (East Asian Studies) and the Princeton University Art Museum (Should it be counted?). The project is under active development.

## Why

A 19th-century Japanese colour woodblock print (*ukiyo-e*) is built from successive printing passes: a printer inks one carved block, presses paper onto it, and repeats with the next. Only the finished stack survives, and in it one colour may run across bodies, garments, and landscape. Inks are semi-transparent and overprint each other, and gradients (*bokashi*) are made by wiping ink unevenly, so a photograph of a print does not show the individual layers directly. Paper, fading, and digitization differences make matters harder: two copies of the same design can look very different.

The goal of this project is to recover and explore this layered structure from existing high-resolution museum scans. We treat the task as *color-layer decomposition*, not simple color clustering: estimating where, how strongly, and in what shape each ink contributes to the image. A computational layer is not necessarily one printing pass or one woodblock, and this tool does not claim to reconstruct how a print was made (Shall we include this sentence here?). Its aim is to give researchers and students a way to look at prints as layered color systems, as a research aid and a teaching resource.

## How

We build a lightweight Python package that decomposes a print image into a small number of soft color layers that can represent overprinting and gradients, using methods that draw on published work. The first version is a [marimo](https://marimo.io/) notebook, exported as HTML + WebAssembly and hosted on GitHub Pages, so it runs in the browser with no installation and no uploads: images stay on the user's computer. A user drags in a print, chooses the number of layers, and inspects the result in a viewer that turns layers on and off and adjusts their opacity. Exporting layers to editors such as GIMP is planned.

```mermaid
flowchart LR
    scan["Museum scan<br/>(local image file)"]

    subgraph pkg["Python package: lifting_layers"]
        direction TB
        prep["Preprocess<br/>crop, normalize, filter"]
        decomp["Decompose into layers<br/>computational method"]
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
    export -.-> editors["Layer-based image editors"]
```


## Development

This project uses [git-flow-next](https://git-flow.sh/) with the classic preset (`main` and `develop`):

```bash
git flow init --preset=classic
```

Code in this repository is released under the [Apache 2.0 license](LICENSE). Digitized images from museum collections are used for research purposes and are not stored in or republished by this repository.
