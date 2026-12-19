"""Top-level driver: ``wecSim(...)`` == initializeWecSim + sim + postProcessWecSim."""
from __future__ import annotations

import time as _time

import numpy as np


def _aslist(x):
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return [v for v in x if v is not None]
    # 1-based containers (MList) or generic iterables of objects
    if hasattr(x, "__iter__") and not hasattr(x, "type"):
        return [v for v in x if v is not None]
    return [x]


def initialize(simu, waves, body, constraint=None, pto=None, mooring=None):
    """Pre-processing identical in spirit to initializeWecSim.m. Returns the waves list."""
    from .bemio.h5io import read_bemio_h5

    waves_list = _aslist(waves)
    bodies = _aslist(body)
    for w in waves_list:
        w.checkInputs()
    simu.checkInputs()
    nh = nd = 0
    for ii, b in enumerate(bodies, start=1):
        b.setNumber(ii)
        if b.nonHydro == 0:
            if nd:
                raise ValueError("All hydro bodies must be specified before any drag bodies.")
            nh += 1
        else:
            nd += 1
    simu.numHydroBodies, simu.numDragBodies = nh, nd
    for b in bodies[:nh]:
        # MATLAB `find(...)` returns a 1x1 array (e.g. Variable_Hydro/Passive_Yaw): make it an int
        b.variableHydro["hydroForceIndexInitial"] = int(np.ravel(b.variableHydro["hydroForceIndexInitial"])[0])
        b.setDOF(nh, simu.b2b)
        if b.useH5:
            for iH, f in enumerate(b.h5File, start=1):
                b.loadHydroData(read_bemio_h5(f, b.number, b.meanDrift), iH)
        else:
            for iH, hs in enumerate(b.hydroStruct, start=1):
                b.loadHydroData(hs, iH)
        for wv in waves_list:
            b.checkInputs(simu.explorer, simu.stateSpace, simu.FIR, getattr(wv, "typeNum", None))
    for lst, attr in ((constraint, "numConstraints"), (pto, "numPtos"), (mooring, "numMoorings")):
        objs = _aslist(lst)
        setattr(simu, attr, len(objs))
        for k, o in enumerate(objs, start=1):
            o.checkInputs()
            o.setNumber(k)
            if hasattr(o, "setOrientation"):
                o.setOrientation()
            if hasattr(o, "setPretension"):
                o.setPretension()
            if hasattr(o, "setLoc"):
                o.setLoc()
            if getattr(o, "lookupTableFlag", 0) == 1 and o.lookupTable is None:
                o.loadLookupTable()
    simu.setup()
    if nh:
        hd0 = bodies[0].hydroData[bodies[0].variableHydro["hydroForceIndexInitial"] - 1]
        sp = hd0.simulation_parameters
        for wv in waves_list:
            wv.setup(np.asarray(sp.w, float).ravel(), sp.waterDepth, simu.rampTime, simu.dt, simu.maxIt,
                     simu.time, simu.gravity, simu.rho)
            bdir = np.atleast_1d(np.asarray(sp.direction, float))
            wdir = np.atleast_1d(np.asarray(wv.direction, float))
            if wdir.min() < bdir.min() - 1e-9 or wdir.max() > bdir.max() + 1e-9:
                raise ValueError("waves.direction outside of range of available hydro data")
    else:
        for wv in waves_list:
            wv.setup(None, None, simu.rampTime, simu.dt, simu.maxIt, simu.time, simu.gravity, simu.rho)
    seen = []
    for b in bodies[:nh]:
        # pywecsim extension: body-specific incident waves (bodyClass.setIncidentWave)
        if b.incidentWave is not None:
            iw = b.incidentWave
            if any(iw is wv for wv in waves_list):
                raise ValueError("body.incidentWave must be a separate waveClass object, not a global wave")
            if any(iw is o for o in seen):
                raise ValueError("each body needs its own incidentWave object (it is set up on that body's "
                                 "BEM frequency grid); use copy.deepcopy to share a wave definition")
            seen.append(iw)
            iw.checkInputs()
            spb = b.hydroData[b.variableHydro["hydroForceIndexInitial"] - 1].simulation_parameters
            iw.setup(np.asarray(spb.w, float).ravel(), spb.waterDepth, simu.rampTime, simu.dt, simu.maxIt,
                     simu.time, simu.gravity, simu.rho)
            b.checkIncidentWave(waves_list)
    for b in bodies:
        if b.nonlinearHydro > 0 or simu.paraview.get("option", 0) == 1 or b.morisonElement["option"] or \
                (b.geometryFile not in (None, "", "NONE") and b.nonlinearHydro):
            b.importBodyGeometry(simu.domainSize)
    for b in bodies[:nh]:
        for iH in range(1, len(b.hydroData) + 1):
            b.hydroForcePre(waves_list, simu, iH)
    for b in bodies[nh:]:
        b.dragForcePre(simu.rho)
    wv0 = waves_list[0]
    if wv0.type not in ("noWave", "regular") and nh:
        for b in bodies[:nh]:
            irf_t = np.asarray(b.hydroData[0].hydro_coeffs.radiation_damping.impulse_response_fun.t).ravel()
            if simu.cicEndTime > irf_t.max() + 1e-9:
                raise ValueError("simu.cicEndTime is larger than the length of the IRF")
    for b in bodies[:nh]:
        b.adjustMassMatrix(simu.b2b, simu.rho)
    return waves_list


def wecSim(simu, waves, body, constraint=None, pto=None, mooring=None, plugins=None,
           response=True, verbose=None, cable=None):
    """Run a WEC-Sim simulation and return ``output`` (responseClass, or dict if response=False)."""
    from .core.postprocess import build_output
    from .core.solver import WecSimModel

    verbose = simu.verbose if verbose is None else verbose
    t0 = _time.time()
    waves_list = initialize(simu, waves, body, constraint, pto, mooring)
    bodies = _aslist(body)
    # adjustMassMatrix modified hf.fAddedMass; the solver does its own split from the originals
    for b in bodies[:simu.numHydroBodies]:
        b.restoreMassMatrix()
    plugins = list(plugins or [])
    from .core import plugins as _pl
    plugins += _pl.auto_plugins(simu, waves_list, bodies)
    cables = _aslist(cable)
    simu.numCables = len(cables)
    for k, c in enumerate(cables, start=1):
        if hasattr(c, "checkInputs"):
            c.checkInputs()
        if hasattr(c, "setNumber"):
            c.setNumber(k)
    model = WecSimModel(simu, waves_list, bodies, _aslist(constraint), _aslist(pto), _aslist(mooring),
                        plugins=plugins, cables=cables)
    if verbose:
        print(f"pywecsim pre-processing: {_time.time() - t0:.2f} s")
    t1 = _time.time()
    logs = model.run()
    if verbose:
        print(f"pywecsim simulation: {_time.time() - t1:.2f} s ({len(logs)} steps)")
    dec = max(1, int(round(simu.dtOut / simu.dt)))
    out = build_output(model, logs, decimate=dec)
    out["model"] = model
    if response:
        from .io.response import responseClass
        # PTO-Sim blocks (wecsim.ptosim) log ptoSim<i>_out; output.ptoSim is sorted by number
        ptosim = sorted((o for p in plugins if hasattr(p, "ptosim_outputs") for o in p.ptosim_outputs()),
                        key=lambda o: o["number"])
        resp = responseClass(out["bodies"], out["ptos"], out["constraints"], ptosim or None,
                             out.get("cables"), out["mooring"], out["wave"])
        resp.model = model
        # postProcessWecSim: read MoorDyn line outputs written during the run
        line_count = 0
        for k, m in enumerate(_aslist(mooring), start=1):
            if getattr(m, "moorDyn", 0) == 1:
                coupler = getattr(simu, "_moorDynCoupler", None)
                path = getattr(coupler, "path", None) or m.moorDynInputFile
                try:
                    resp.loadMoorDyn(m.moorDynLines, path, k, line_count)
                except OSError as e:
                    print(f"MoorDyn output not found ({e})")
                line_count += int(m.moorDynLines or 0)
        _save_outputs(simu, resp, bodies, waves_list)
        return resp
    return out


def _save_outputs(simu, resp, bodies, waves_list):
    """simu.saveWorkspace / saveStructure / saveText / paraview.option (wecSim.m, stopWecSim.m)."""
    import os
    want = any(getattr(simu, k, 0) for k in ("saveWorkspace", "saveStructure", "saveText")) or \
        (simu.paraview or {}).get("option", 0) == 1
    if not want:
        return
    outdir = os.path.join(getattr(simu, "caseDir", None) or os.getcwd(), str(simu.outputDir).lstrip("./") or "output")
    os.makedirs(outdir, exist_ok=True)
    name = os.path.splitext(os.path.basename(str(simu.simMechanicsFile)))[0]
    name = "wecsim" if name in ("", "NOT DEFINED") else name
    if getattr(simu, "saveWorkspace", 0):
        resp.save_mat(os.path.join(outdir, f"{name}_matlabWorkspace.mat"))
    if getattr(simu, "saveStructure", 0):
        resp.save_mat(os.path.join(outdir, f"{name}_output.mat"))
        resp.save_h5(os.path.join(outdir, f"{name}_output.h5"))
    if getattr(simu, "saveText", 0):
        resp.writeText(outdir)
    if (simu.paraview or {}).get("option", 0) == 1:
        from .io.paraview import write_paraview
        path = simu.paraview.get("path") or "vtk"
        if not os.path.isabs(path):
            path = os.path.join(getattr(simu, "caseDir", None) or os.getcwd(), path)
        write_paraview(resp, simu, bodies, waves_list[0], path=path, case_name=name)
