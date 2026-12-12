"""Read the topology of a WEC-Sim Simulink model (``.slx``) without MATLAB.

A ``.slx`` file is an OPC zip archive of XML. Two layouts exist:

* R2019+ : ``simulink/systems/system_root.xml`` with one ``system_<SID>.xml`` per subsystem
  (``<System Ref="system_N"/>`` inside the ``<Block>``);
* older  : everything in ``simulink/blockdiagram.xml`` with the ``<System>`` nested in ``<Block>``.

Every WEC-Sim library block (``Rigid Body``, ``Floating (3DOF)``, ``Translational PTO`` ...) is a
``Reference`` block whose ``SourceBlock`` names the library path and whose mask parameter
(``body``/``constraint``/``pto``/``mooring``/``cable``/``ptoSim``) holds the WEC-Sim object it
refers to (``'pto(1)'``).  Physical (Simscape) connections are ``<Line>`` elements whose ``Src``/
``Dst`` are ``"<SID>#lconn:<k>"`` / ``"<SID>#rconn:<k>"`` (left / right physical ports), with
``<Branch>`` children (possibly nested) for branched lines.  All ports on one line form a node.

Which side is base (B) and which follower (F) is **defined per library block** by the
``PMIOPort`` blocks in ``source/lib/WEC-Sim/*.slx`` (``Side`` + ``Port`` number).  Note the
quirk: ``Translational PTO`` has F on the left and B on the right, every other two-port block has
B left / F right.  The table :data:`LIBRARY_PORTS` was generated from the reference library with
:func:`library_port_table` (and is re-checked in the tests).

Public API: :func:`read_slx` -> :class:`SlxModel`, :func:`slx_connections` -> list of dicts.
"""
from __future__ import annotations

import re
import warnings as _warnings
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["read_slx", "slx_connections", "SlxModel", "SlxBlock", "SlxConnection",
           "LIBRARY_PORTS", "library_port_table", "normalize_block_name"]


def normalize_block_name(name: str) -> str:
    """'Translational PTO\\nActuation Force' -> 'Translational PTO Actuation Force'."""
    return re.sub(r"\s+", " ", name or "").strip()


# --------------------------------------------------------------------------------------------
# Library port table:  block name -> (kind, mask parameter, {('lconn'|'rconn', k): port name})
# Generated from ref/WEC-Sim/source/lib/WEC-Sim/*.slx and MOST_Lib.slx (see library_port_table).
# --------------------------------------------------------------------------------------------
_BF = {("lconn", 1): "B", ("rconn", 1): "F"}
_FB = {("lconn", 1): "F", ("rconn", 1): "B"}
_CONN = {("rconn", 1): "Conn"}

LIBRARY_PORTS: dict[str, tuple[str, str | None, dict]] = {
    # Body elements
    "Rigid Body": ("body", "body", _CONN),
    "Flex Body": ("body", "body", _CONN),
    "Drag Body": ("body", "body", _CONN),          # legacy (<= v4)
    "Nonhydro Body": ("body", "body", _CONN),      # legacy
    # Frames
    "Global Reference Frame": ("frame", None, _CONN),
    # Constraints
    "Fixed": ("constraint", "constraint", _BF),
    "Floating (3DOF)": ("constraint", "constraint", _BF),
    "Floating (6DOF)": ("constraint", "constraint", _BF),
    "Rotational": ("constraint", "constraint", _BF),
    "Spherical": ("constraint", "constraint", _BF),
    "Translational": ("constraint", "constraint", _BF),
    "Rigid": ("constraint", "constraint", _BF),          # legacy
    "Heave": ("constraint", "constraint", _BF),          # legacy
    "Pitch": ("constraint", "constraint", _BF),          # legacy
    # PTOs (Translational PTO is the odd one: F left, B right)
    "Translational PTO": ("pto", "pto", _FB),
    "Translational PTO Actuation Force": ("pto", "pto", _BF),
    "Translational PTO Actuation Motion": ("pto", "pto", _BF),
    "Rotational PTO": ("pto", "pto", _BF),
    "Rotational PTO Actuation Torque": ("pto", "pto", _BF),
    "Rotational PTO Actuation Motion": ("pto", "pto", _BF),
    "Spherical PTO": ("pto", "pto", _BF),
    "Universal PTO": ("pto", "pto", _BF),
    # Cables
    "Cable": ("cable", "cable", _BF),
    # Moorings (base is the world)
    "MooringMatrix": ("mooring", "mooring", {("lconn", 1): "F"}),
    "MooringLookupTable": ("mooring", "mooring", {("lconn", 1): "F"}),
    "MooringNLStatic": ("mooring", "mooring", {("lconn", 1): "F"}),
    "MoorDynConnection": ("mooring", "mooring", {("lconn", 1): "F", ("lconn", 2): "B"}),
    "MoorDyn": ("mooring", "mooring", {("lconn", 1): "F"}),        # legacy single block
    "MoorDynCaller": ("moordyn", None, {}),
    # PTO-Sim (signal-domain blocks)
    "Direct Drive Linear Generator": ("ptosim", "ptoSim", {}),
    "Direct Drive Rotary Generator": ("ptosim", "ptoSim", {}),
    "Electric Generator Equivalent Circuit": ("ptosim", "ptoSim", {}),
    "Simple Direct Drive PTO": ("ptosim", "ptoSim", {}),
    "Check Valve": ("ptosim", "ptoSim", {}),
    "Compressible Fluid Piston": ("ptosim", "ptoSim", {}),
    "Gas-Charged Hydraulic Accumulator": ("ptosim", "ptoSim", {}),
    "Hydraulic Motor": ("ptosim", "ptoSim", {}),
    "Rectifying Check Valve": ("ptosim", "ptoSim", {}),
    "Rotary to Linear Adjustable Rod": ("ptosim", "ptoSim", {}),
    "Rotary to Linear Crank": ("ptosim", "ptoSim", {}),
    # MOST
    "Wind turbine": ("windturbine", "windTurbine", _CONN),
}

_WECSIM_LIBS = ("WECSim_Lib", "MOST_Lib")
_CONNECTOR_KINDS = ("constraint", "pto", "cable", "mooring")
_FRAME_SOURCES = ("sm_lib/Frames and Transforms/World Frame",)
_TRANSPARENT = ("sm_lib/Frames and Transforms/Rigid Transform",)
_IGNORED_SOURCES = ("nesl_utility/Solver Configuration", "sm_lib/Utilities/Mechanism Configuration",
                    "nesl_utility/PS-Simulink Converter", "nesl_utility/Simulink-PS Converter")
_IGNORED_TYPES = {"PMIOPort", "Inport", "Outport", "Terminator", "Scope", "Display",
                  "ToWorkspace", "Ground", "Note", "Annotation"}


# --------------------------------------------------------------------------------------------
@dataclass
class SlxBlock:
    sid: str
    name: str
    path: str                     # Simulink path inside the model ('Sub/Block')
    block_type: str               # Simulink BlockType ('Reference', 'SubSystem', ...)
    source_block: str | None      # library path (SourceBlock / AncestorBlock)
    lib_block: str | None         # normalized WEC-Sim library block name, None for user blocks
    kind: str                     # body|frame|constraint|pto|cable|mooring|moordyn|ptosim|windturbine|simscape|user
    object: str | None            # mask value, e.g. 'pto(1)'
    params: dict = field(default_factory=dict)
    port_counts: list | None = None


@dataclass
class SlxConnection:
    object: str | None            # 'pto(1)'
    type: str                     # library block name 'Translational PTO'
    kind: str                     # 'constraint' | 'pto' | 'cable' | 'mooring' | 'simscape_joint'
    base: str | None              # 'world' | 'body(2)' | other connector id | None (unconnected)
    follower: str | None
    block: str = ""               # Simulink block path
    source_block: str = ""

    def as_dict(self) -> dict:
        return {"object": self.object, "type": self.type, "kind": self.kind, "base": self.base,
                "follower": self.follower, "block": self.block, "source_block": self.source_block}


@dataclass
class SlxModel:
    path: str
    blocks: list[SlxBlock]
    connections: list[SlxConnection]
    warnings: list[str]
    user_blocks: list[SlxBlock]

    @property
    def bodies(self) -> list[SlxBlock]:
        return [b for b in self.blocks if b.kind == "body"]

    def connection_dicts(self) -> list[dict]:
        return [c.as_dict() for c in self.connections]

    def find(self, obj: str) -> SlxConnection | None:
        key = _norm_obj(obj)
        for c in self.connections:
            if c.object is not None and _norm_obj(c.object) == key:
                return c
        return None

    def summary(self) -> str:
        lines = [f"Simulink model {self.path}"]
        for b in self.bodies:
            lines.append(f"  {b.lib_block}: {b.object}")
        for c in self.connections:
            lines.append(f"  {c.type}: {c.object}  base={c.base}  follower={c.follower}")
        for w in self.warnings:
            lines.append(f"  WARNING: {w}")
        return "\n".join(lines)


def _norm_obj(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


# --------------------------------------------------------------------------------------------
class _UnionFind:
    def __init__(self):
        self.p: dict = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


def _props(el) -> dict:
    return {p.get("Name"): (p.text or "") for p in el.findall("P")}


_PORT_RE = re.compile(r"^(?P<sid>[^#]+)#(?P<side>lconn|rconn|in|out|trigger|enable|state|ifaction|reset)"
                      r":(?P<k>\d+)$")
_OLD_PORT_RE = re.compile(r"^(?P<side>LConn|RConn)(?P<k>\d+)$")


def _lib_name(source: str | None) -> str | None:
    """Map a SourceBlock path to a WEC-Sim library block name (or None)."""
    if not source:
        return None
    src = normalize_block_name(source)
    root = src.split("/", 1)[0]
    if root not in _WECSIM_LIBS and not root.startswith("WECSim_Lib"):
        return None
    name = src.rsplit("/", 1)[-1]
    if name in LIBRARY_PORTS:
        return name
    # Nested library-internal blocks (e.g. 'Rigid Body/Hydrodynamic Body/...') are parts of a
    # library block whose link was broken/expanded: report as library internals.
    return "__internal__"


class _Reader:
    def __init__(self, path: Path):
        self.path = path
        self.z = zipfile.ZipFile(path)
        self.names = set(self.z.namelist())
        self.uf = _UnionFind()
        self.blocks: list[SlxBlock] = []
        self.port_owner: dict = {}     # port node -> (SlxBlock, label)
        self.warnings: list[str] = []
        self.user_blocks: list[SlxBlock] = []
        self.signal_edges: list[tuple] = []  # (src block, dst block, dst port)
        self.by_sid: dict[str, SlxBlock] = {}

    # -- XML access -------------------------------------------------------------------------
    def root_system(self):
        if "simulink/systems/system_root.xml" in self.names:
            return ET.fromstring(self.z.read("simulink/systems/system_root.xml"))
        if "simulink/blockdiagram.xml" in self.names:
            bd = ET.fromstring(self.z.read("simulink/blockdiagram.xml"))
            sysel = bd.find("Model/System")
            if sysel is None:
                sysel = bd.find("Library/System")
            if sysel is not None:
                return sysel
        raise ValueError(f"{self.path}: no Simulink system found (unsupported .slx layout)")

    def subsystem(self, block_el):
        s = block_el.find("System")
        if s is None:
            return None
        ref = s.get("Ref")
        if ref:
            fn = f"simulink/systems/{ref}.xml"
            if fn not in self.names:
                self.warnings.append(f"missing subsystem file {fn}")
                return None
            return ET.fromstring(self.z.read(fn))
        return s

    # -- parsing ----------------------------------------------------------------------------
    def parse(self):
        self._system(self.root_system(), "", top=True)
        if not self.blocks:
            self.warnings.append("model contains no blocks (empty model)")
        return self

    def _system(self, sysel, prefix: str, top=False, user_parent: SlxBlock | None = None):
        local: dict[str, SlxBlock] = {}
        name_to_sid: dict[str, str] = {}
        sub_ports: list[tuple] = []
        for b in sysel.findall("Block"):
            P = _props(b)
            I = {p.get("Name"): (p.text or "") for p in b.findall("InstanceData/P")}
            # mask values may also be stored as MaskParameter in non-library (copied) blocks
            mask = b.find("Mask")
            if mask is not None:
                for mp in mask.findall("MaskParameter"):
                    v = mp.find("Value")
                    if mp.get("Name") and v is not None:
                        I.setdefault(mp.get("Name"), v.text or "")
            sid = b.get("SID") or ""
            name = b.get("Name") or ""
            path = f"{prefix}{normalize_block_name(name)}"
            btype = b.get("BlockType") or ""
            source = P.get("SourceBlock") or P.get("AncestorBlock") or None
            source = normalize_block_name(source) if source else None
            lib = _lib_name(source)
            commented = P.get("Commented", "off")
            if commented == "on":
                self.warnings.append(f"'{path}' is commented out in the model (ignored)")
                continue
            if commented == "through":
                self.uf.union((sid, "lconn", 1), (sid, "rconn", 1))
                self.warnings.append(f"'{path}' is commented through (treated as a pass-through)")
                continue
            if lib == "__internal__":
                kind, obj = "internal", None
            elif lib is not None:
                kind, mparam, _ = LIBRARY_PORTS[lib]
                obj = I.get(mparam) if mparam else None
                if obj is not None:
                    obj = obj.strip()
            elif source and source.startswith("sm_lib/Joints/"):
                kind, obj = "simscape_joint", None
            elif source in _FRAME_SOURCES:
                kind, obj = "world", None
            elif source in _TRANSPARENT:
                kind, obj = "transform", None
            else:
                kind, obj = "user", None
            ports = None
            if P.get("Ports"):
                try:
                    ports = [int(x) for x in re.findall(r"-?\d+", P["Ports"])]
                except ValueError:
                    ports = None
            blk = SlxBlock(sid=sid, name=name, path=path, block_type=btype, source_block=source,
                           lib_block=lib if lib != "__internal__" else None, kind=kind,
                           object=obj, params=I, port_counts=ports)
            self.blocks.append(blk)
            local[sid] = blk
            self.by_sid[sid] = blk
            name_to_sid[name] = sid

            if kind == "user":
                if btype not in _IGNORED_TYPES and source not in _IGNORED_SOURCES and user_parent is None:
                    self.user_blocks.append(blk)
                if btype == "SubSystem":
                    inner = self.subsystem(b)
                    if inner is not None:
                        pm = self._system(inner, path + "/", user_parent=user_parent or blk)
                        sub_ports.append((sid, pm))
            elif kind == "transform":
                self.uf.union((sid, "lconn", 1), (sid, "rconn", 1))
                self.warnings.append(f"'{path}': Rigid Transform between physical connections is "
                                     "treated as a direct connection (frame offset ignored)")
            elif kind == "internal":
                self.warnings.append(f"'{path}': WEC-Sim library internals ({source}) found "
                                     "outside a library block (broken/disabled library link?)")

        # Lines
        for ln in sysel.findall("Line"):
            self._line(ln, local, name_to_sid)

        # PMIOPorts of this system (returned to the parent to bridge subsystem ports)
        pmio = []
        for b in sysel.findall("Block"):
            if b.get("BlockType") == "PMIOPort":
                P = _props(b)
                pmio.append((int(P.get("Port", "1") or 1), P.get("Side", "Left"), b.get("SID")))
        # bridge user subsystem ports to the inside PMIOPorts
        for sid, inner_pm in sub_ports:
            inner_pm = sorted(inner_pm)
            lefts = [p for p in inner_pm if p[1] == "Left"]
            rights = [p for p in inner_pm if p[1] != "Left"]
            for k, p in enumerate(lefts, 1):
                self._bridge((sid, "lconn", k), p[2])
            for k, p in enumerate(rights, 1):
                self._bridge((sid, "rconn", k), p[2])
        return pmio

    def _bridge(self, outer, pm_sid):
        self.uf.union(outer, (pm_sid, "rconn", 1))
        self.uf.union(outer, (pm_sid, "lconn", 1))

    def _endpoint(self, P, which, name_to_sid):
        txt = P.get(which)
        if txt:
            m = _PORT_RE.match(txt.strip())
            if m:
                return (m["sid"], m["side"], int(m["k"]))
            return None
        # very old format: SrcBlock/SrcPort
        blk = P.get(which + "Block")
        port = P.get(which + "Port")
        if blk and port:
            sid = name_to_sid.get(blk)
            m = _OLD_PORT_RE.match(port)
            if sid and m:
                return (sid, m["side"].lower(), int(m["k"]))
            if sid and port.isdigit():
                return (sid, "out" if which == "Src" else "in", int(port))
        return None

    def _line(self, ln, local, name_to_sid):
        eps = []

        def collect(el):
            P = _props(el)
            for w in ("Src", "Dst"):
                ep = self._endpoint(P, w, name_to_sid)
                if ep:
                    eps.append((w, ep))
            for br in el.findall("Branch"):
                collect(br)

        collect(ln)
        phys = [ep for _, ep in eps if ep[1] in ("lconn", "rconn")]
        for a, b in zip(phys, phys[1:]):
            self.uf.union(a, b)
        for ep in phys:
            self.uf.find(ep)
        # signal lines: record which blocks feed which
        srcs = [ep for w, ep in eps if w == "Src" and ep[1] == "out"]
        dsts = [ep for w, ep in eps if w == "Dst" and ep[1] not in ("lconn", "rconn")]
        for s in srcs:
            for d in dsts:
                self.signal_edges.append((s, d))

    # -- topology ---------------------------------------------------------------------------
    def build(self) -> SlxModel:
        # label every port node owned by a body/world/connector
        nets: dict = {}
        for blk in self.blocks:
            if blk.kind in ("body", "frame", "world", "windturbine"):
                lab = {"body": blk.object, "frame": "world", "world": "world",
                       "windturbine": None}[blk.kind]
                if lab is None:
                    continue
                for node in ((blk.sid, "rconn", 1), (blk.sid, "lconn", 1)):
                    if node in self.uf.p:
                        nets.setdefault(self.uf.find(node), []).append(("anchor", lab, blk))
            elif blk.kind in _CONNECTOR_KINDS or blk.kind == "simscape_joint":
                pmap = LIBRARY_PORTS[blk.lib_block][2] if blk.lib_block else _BF
                for (side, k), pname in pmap.items():
                    node = (blk.sid, side, k)
                    if node in self.uf.p:
                        nets.setdefault(self.uf.find(node), []).append((pname, blk, blk))

        conns: list[SlxConnection] = []
        for blk in self.blocks:
            if blk.kind not in _CONNECTOR_KINDS and blk.kind != "simscape_joint":
                continue
            pmap = LIBRARY_PORTS[blk.lib_block][2] if blk.lib_block else _BF
            ends = {}
            for (side, k), pname in pmap.items():
                node = (blk.sid, side, k)
                ends[pname] = self._resolve(node, blk, nets) if node in self.uf.p else None
            base = ends.get("B")
            if blk.kind == "mooring" and "B" not in ends:
                base = "world"
            follower = ends.get("F")
            typ = blk.lib_block or normalize_block_name(blk.source_block or blk.name)
            ident = blk.object or blk.path
            if blk.kind == "simscape_joint":
                self.warnings.append(f"'{blk.path}': Simscape joint ({blk.source_block}) is not a "
                                     "WEC-Sim block; needs a manual constraint definition")
            if follower is None:
                self.warnings.append(f"{ident} ({typ}): follower port not connected")
            if base is None:
                self.warnings.append(f"{ident} ({typ}): base port not connected")
            conns.append(SlxConnection(object=blk.object, type=typ, kind=blk.kind, base=base,
                                       follower=follower, block=blk.path,
                                       source_block=blk.source_block or ""))

        # user blocks + what they drive
        for ub in self.user_blocks:
            msg = (f"user Simulink block '{ub.path}' ({ub.source_block or ub.block_type}) is not a "
                   "WEC-Sim library block and must be ported manually")
            driven = sorted({self.by_sid[d[0]].object or self.by_sid[d[0]].path
                             for s, d in self.signal_edges
                             if s[0] == ub.sid and d[0] in self.by_sid
                             and self.by_sid[d[0]].kind in _CONNECTOR_KINDS + ("body",)})
            if driven:
                msg += f" (drives signal inputs of {', '.join(driven)})"
            self.warnings.append(msg)
        for blk in self.blocks:
            if blk.kind in _CONNECTOR_KINDS + ("body",) and blk.lib_block and \
                    blk.port_counts and blk.port_counts[0] > 0:
                feeders = [s for s, d in self.signal_edges if d[0] == blk.sid]
                if not feeders:
                    self.warnings.append(f"{blk.object} ({blk.lib_block}): signal input not connected")
        objs = [c.object for c in conns if c.object]
        dup = {o for o in objs if objs.count(o) > 1}
        for o in sorted(dup):
            self.warnings.append(f"object {o} is used by more than one block")
        return SlxModel(path=str(self.path), blocks=self.blocks, connections=conns,
                        warnings=self.warnings, user_blocks=self.user_blocks)

    def _resolve(self, node, me, nets):
        members = nets.get(self.uf.find(node), [])
        anchors = sorted({lab for typ, lab, _ in members if typ == "anchor"})
        if len(anchors) == 1:
            return anchors[0]
        if len(anchors) > 1:
            self.warnings.append(f"{me.object or me.path}: port connected to several bodies {anchors}")
            return anchors[0]
        others = [b for typ, b, _ in members if typ != "anchor" and b is not me]
        if others:
            o = others[0]
            return o.object or o.path
        return None


def read_slx(path) -> SlxModel:
    """Parse a WEC-Sim ``.slx`` model and return its topology (:class:`SlxModel`)."""
    path = Path(path)
    with _warnings.catch_warnings():
        r = _Reader(path).parse()
    return r.build()


def slx_connections(path) -> list[dict]:
    """List of ``{object, type, kind, base, follower, block, source_block}`` for every
    constraint / PTO / cable / mooring block of the model."""
    return read_slx(path).connection_dicts()


# --------------------------------------------------------------------------------------------
def library_port_table(lib_dir) -> dict[str, tuple[str, dict]]:
    """Regenerate the port table from the WEC-Sim library ``.slx`` files in ``lib_dir``
    (``ref/WEC-Sim/source/lib/WEC-Sim``).  Returns ``{block name: (mask params, {(side,k): port})}``.
    """
    out = {}
    for f in sorted(Path(lib_dir).glob("*.slx")):
        r = _Reader(f)
        root = r.root_system()

        def walk(sysel, depth):
            for b in sysel.findall("Block"):
                if b.get("BlockType") != "SubSystem":
                    continue
                inner = r.subsystem(b)
                if inner is None:
                    continue
                mask = b.find("Mask")
                if mask is None:
                    if depth == 0:
                        walk(inner, depth + 1)
                    continue
                pm = []
                for pb in inner.findall("Block"):
                    if pb.get("BlockType") == "PMIOPort":
                        P = _props(pb)
                        pm.append((int(P.get("Port", "1") or 1), P.get("Side", "Left"), pb.get("Name")))
                pm.sort()
                ports = {}
                for side, lab in (("Left", "lconn"), ("Right", "rconn")):
                    for k, p in enumerate([p for p in pm if p[1] == side], 1):
                        ports[(lab, k)] = p[2]
                mparams = [mp.get("Name") for mp in mask.findall("MaskParameter")]
                out[normalize_block_name(b.get("Name"))] = (mparams, ports)

        walk(root, 0)
    return out
