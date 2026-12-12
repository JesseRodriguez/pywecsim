# Tutorials

Executed Jupyter notebooks that walk through pywecsim, from a first RM3 simulation to writing
your own plugin. They are rendered as stored, with their outputs, so you can read them here
without running anything. Download them from
[`examples/tutorials`](https://github.com/JesseRodriguez/pywecsim/tree/main/examples/tutorials)
to run them yourself.

<!-- TUTORIALS_TABLE -->

!!! tip "Running the notebooks"
    ```bash
    uv pip install -e ".[all]" jupyterlab
    scripts/fetch_reference_data.sh            # the notebooks use WEC-Sim's example data
    jupyter lab examples/tutorials
    ```

## Where to go next

- [User guide](../user-guide/index.md): every property, with MATLAB/Python side by side.
- [Applications](../applications/index.md): the 43 ported WEC-Sim applications.
- [Plugins & extending](../user-guide/plugins.md): turn your Simulink blocks into Python.
