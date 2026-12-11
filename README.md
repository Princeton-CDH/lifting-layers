# Lifting Layers

An interactive [marimo](https://marimo.io/) notebook for teaching with Japanese color woodblock prints (*ukiyo-e*), developed for the [CDH](https://cdh.princeton.edu/) project Lifting Layers, a research partnership with Paize Keulemans (East Asian Studies).

## Why

A color woodblock print is made by printing many inked blocks on top of each other, but only the finished print survives, so its color layers can't be seen directly. This notebook splits a print image into a small number of overlapping color layers, so that students can look at a print as a layered color system and discuss how it might have been made. The layers are a computational approximation, not a reconstruction of the actual printing passes or woodblocks.

## Approach

The notebook decomposes an image into soft color layers, where each layer is a color plus a per-pixel weight, so a pixel can belong partly to several layers. The layer colors are chosen automatically from the image. The decomposition applies computational methods drawn from published work on soft color segmentation; The specific method and its sources will be documented once the notebook is ready.

The notebook is exported as HTML + WebAssembly and hosted on GitHub Pages, so it runs in the browser with no installation, and images stay on the user's computer. A user loads an image and inspects the result in a viewer that turns layers on and off and adjusts their opacity.

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 20, "rankSpacing": 30}}}%%
flowchart LR
    subgraph input["Input"]
        direction TB
        load["load_image"]
        prep["preprocess"]
        load --> prep
    end

    subgraph method["Decomposition (FSCS)"]
        direction TB
        palette["auto_palette"]
        decomp["decompose"]
        palette --> decomp
    end

    subgraph viewer["Viewer"]
        direction TB
        display["display_layers"]
        stack["stack_layers"]
        display ~~~ stack
    end

    file(["Image file"]) --> load
    prep --> palette
    decomp --> viewer
```

## Development

This project uses [GitHub flow](https://docs.github.com/en/get-started/using-github/github-flow): create a branch from `main`, open a pull request, and merge after review.

### Local development

Use `uv` to install dependencies and run the [marimo](https://marimo.io/) notebook.

```bash
uv sync --dev
uv run marimo edit lifting_layers.py
```

To test or debug the HTML+WASM export locally, export in edit mode and serve:

```bash
uv run marimo export html-wasm --mode edit lifting_layers.py -o test/index.html
python -m http.server --directory test
```

This project uses a simplified branching pattern (no `develop` branch or tagged releases). If you would like to use git flow, install [git-flow-next](https://git-flow.sh/) and initialize it with the GitHub Flow branching pattern.

```bash
git flow init --preset=github
```

Before committing any changes to this repository, install [pre-commit](https://pre-commit.com/) and configured pre-commit hooks:

```bash
uv tool install pre-commit --with pre-commit-uv
pre-commit install
```

To update pre-commit hooks to latest versions, use:

```bash
pre-commit autoupdate --freeze
```

Code in this repository is released under the [Apache 2.0 license](LICENSE).
