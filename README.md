# Lifting Layers

Interactive [marimo](https://marimo.io/) notebook developed for the [CDH](https://cdh.princeton.edu/) project Lifting Layers.

## Local development

Use `uv` to install dependencies and run the notebook.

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

## License

Code in this repository is released under the [Apache 2.0 license](LICENSE).
