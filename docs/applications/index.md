# Applications gallery

All applications from
[WEC-Sim_Applications](https://github.com/WEC-Sim/WEC-Sim_Applications) are ported to
pywecsim. Every port has a `run.py` that loads the **unmodified** WEC-Sim case from the reference
data, adds the application's user Simulink blocks as [plugins](../user-guide/plugins.md), runs
it, checks the results (`main()` asserts them) and writes the figures shown on each page. Each
README documents the Simulink → Python mapping, the validation, and any gaps.

```bash
scripts/fetch_reference_data.sh            # once: WEC-Sim_Applications at the pinned commit
cd examples/applications/End_Stops
python run.py                              # full run, figures in ./figures
python run.py --short                      # quick version (what the test suite runs)
python run.py --outdir /tmp/figs --show    # other figure directory, show the plots
```

<!-- APPLICATIONS_TABLE -->

<!-- GALLERY -->
