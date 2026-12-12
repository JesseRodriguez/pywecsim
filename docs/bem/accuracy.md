# Accuracy & limitations of the BEM step

Two separate questions:

1. Does **BEMIO** (the post-processing) reproduce WEC-Sim's? Yes, to round-off.
2. Does **Capytaine** reproduce **WAMIT**? Closely for the WEC-Sim reference geometries, with
   the specific exceptions listed below.

## BEMIO reproduces WEC-Sim's `.h5` files

Running pywecsim's BEMIO on the WAMIT output shipped with WEC-Sim regenerates WEC-Sim's own
`rm3.h5` and `oswec.h5` to **~1e-15 relative**: coefficients, IRFs and excitation IRFs. The
state-space realisations are equivalent **up to the sign of individual states**, so the
reproduced IRF `ss_K` matches. The readers for NEMOH, AQWA and Capytaine are tested against the
WEC-Sim BEMIO examples (`tests/test_bemio_readers.py`, `tests/test_bemio_wamit_h5.py`).

## Capytaine vs WAMIT

Meshes: the WAMIT `.gdf` files shipped with WEC-Sim (same panels as WAMIT used, including its
irregular-frequency lid) and the STL geometry files. Errors are relative to the peak of the WAMIT
curve, for \(\omega \le 3.9\) rad/s. Direct (potential) formulation.

| Body / quantity | Median error | Max error |
|---|---|---|
| RM3 float, heave added mass \(A_{33}\) | **0.1 %** | 0.5 % |
| RM3 float, heave damping \(B_{33}\) | **0.0 %** | 0.8 % |
| RM3 float, excitation \(\lvert X_1\rvert, \lvert X_3\rvert, \lvert X_5\rvert\) | ≤ 0.1 % | **≤ 1.1 %** |
| RM3 spar, excitation | ≤ 0.2 % | ≤ 1.0 % |
| OSWEC flap (radiation and excitation) | | **≤ 1.2 %** |
| RM3 spar, pitch \(A_{55}\), \(B_{55}\) | 7.3 %, 1.8 % | 7.5 %, 36 % |

![Capytaine (pywecsim) vs WAMIT for the RM3 float and spar, from WAMIT's GDF meshes](../assets/bem/rm3_gdf.png)

??? info "More comparison figures"
    ![RM3 from the STL geometry](../assets/bem/rm3_stl.png)
    ![OSWEC from the WAMIT GDF](../assets/bem/oswec_gdf.png)
    ![OSWEC from the STL geometry](../assets/bem/oswec_stl.png)

    The script `examples/bem/validation/validate_wamit.py` regenerates these figures and
    `summary.json` (needs the reference data and the `bem` extra).

**Why the spar pitch radiation differs.** WAMIT's RM3 GDF contains panels of the float's inner
wall and the spar column that *overlap* (a zero gap between bodies). Such coincident panels bound
no fluid but make the BEM system singular. pywecsim removes them (`coincident="remove"`), while
WAMIT keeps them. The spar's pitch added mass and damping depend on exactly that region. Heave,
surge, excitation and all float coefficients are unaffected. This is a geometry-modelling
difference, not a solver error.

## End-to-end: STL → Capytaine → pywecsim

The full open-source chain (RM3 STL → Capytaine → BEMIO `.h5` → pywecsim) gives an RM3
absorbed power within **0.8 %** (regular waves) and **0.3 %** (irregular waves) of the same
pywecsim simulation driven by WEC-Sim's WAMIT-based `rm3.h5`. For power estimates the BEM
replacement is therefore not the limiting factor.

## Limitations

!!! warning "No second-order QTFs from Capytaine"
    Capytaine solves the first-order problem only. pywecsim can **use** QTFs (`body.QTFs = 1/2`)
    read from WAMIT or NEMOH output, but cannot **compute** them. Mean drift (`mean_drift:
    near_field | far_field`) is available. It is computed from the freely floating RAO, without
    PTO or moorings.

!!! warning "Thin plates and zero gaps"
    A closed-surface BEM cannot represent zero-thickness plates: give them a real thickness.
    Prefer `method: direct` (the default), which is much closer to WAMIT for thin structures
    such as the RM3 heave plate than Capytaine's default indirect method. Coincident panels
    between bodies are removed (see above), which changes coefficients that depend on the gap
    region.

!!! warning "Low \(kh\) in finite depth"
    In finite depth Capytaine cannot solve for \(kh \lesssim 0.1\) and returns NaN at those
    frequencies. pywecsim logs a warning listing the affected frequencies. Start the frequency
    range higher, or use deep water when the depth is large compared with the wavelengths of
    interest.

- **Irregular frequencies:** removed with the interior lid (default on). Without it, use
  `bemio.clean_bem`.
- **Generalized modes:** supported through `BodySpec(generalized_modes=...)` (Python API). The
  RM3/OSWEC validation above covers rigid modes only.
- **Higher-order GDF** (`IGDEF ≠ 0`) is not supported. Low-order panel files only.
- **Licensing:** Capytaine is GPL-3.0 and is an *optional* dependency, imported lazily, so
  `import wecsim` never loads it.
