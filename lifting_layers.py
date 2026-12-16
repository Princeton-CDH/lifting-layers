import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md("""
    # Lifting Layers

    Placeholder notebook.
    """)


if __name__ == "__main__":
    app.run()
