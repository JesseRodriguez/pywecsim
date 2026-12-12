"""MATLAB-compatible uniform random numbers for reproducing WEC-Sim wave phases.

WEC-Sim's ``waveClass.setWavePhase`` (``source/objects/waveClass.m``) does::

    s = RandStream('Threefry', 'Seed', 1);   % fixed seed
    s.Substream = obj.phaseSeed;             % substream selects the realisation
    RandStream.setGlobalStream(s);
    obj.phase = 2*pi*rand(length(obj.direction), obj.bem.count);   % then transposed

Older WEC-Sim releases used ``rng(obj.phaseSeed)`` (Mersenne twister).

What is in this module
----------------------
* :func:`threefry4x64` -- the Random123 Threefry-4x64 block cipher (any round count), pure
  numpy, vectorised over counters.  **Verified** bit-exactly against all nine
  ``threefry4x64`` known-answer vectors from Random123's ``tests/kat_vectors``
  (13, 20 and 72 rounds); see ``tests/test_waves_rng.py``.
* :class:`MatlabTwisterStream` -- ``rng(seed,'twister'); rand(m,n)``.  MATLAB's twister uses
  ``init_genrand(seed)`` + ``genrand_res53`` exactly like ``numpy.random.RandomState(seed)``;
  ``rand(m,n)`` fills column-major.  (Widely reported identical; not re-verified here
  because no MATLAB is available.)
* :class:`MatlabThreefryStream` -- ``RandStream('Threefry','Seed',seed)`` with a
  ``Substream``.

What is verified vs. assumed about MATLAB's Threefry stream
-----------------------------------------------------------
MATLAB documents the generator only as "Threefry 4x64 generator with 20 rounds, period
2^514 (2^256 streams of length 2^258)".  How MATLAB maps ``Seed`` to the 256-bit key,
``Substream`` to the counter, and the 4x64-bit block to doubles is **not documented**.

Ground truth that *is* available:

1. MathWorks' "Control Random Number Generation Across GPU and CPU" page prints
   ``rng(1,"threefry"); rand(1,4)`` -> ``0.1404 0.8197 0.1073 0.4131`` and the default
   GPU stream (threefry, seed 0) ``0.3640 0.5421 0.6543 0.7436``.
2. ``WEC-Sim_Applications/Passive_Yaw/PassiveYawRegression/IrrYaw_org.mat`` stores the
   complete ``waves`` object of an ``irregular``/``EqualEnergy``/``phaseSeed=1`` run
   (500 frequencies, 1 direction).  Its ``waves.phase / (2*pi)`` starts with
   0.14044, 0.81974, 0.10727, 0.41309 -- identical to (1).  So that file was produced by
   the current Threefry code path and contains the first 500 draws of
   ``RandStream('Threefry','Seed',1)`` with ``Substream = 1`` (the default substream,
   so it is also ``rng(1,'threefry')``).  The stored values have >54-bit resolution for
   small values, i.e. MATLAB converts a full 64-bit word to double.

An extensive search of simple key/counter layouts (seed or substream in any key or
counter word, 0/1/2^32/all-ones fill values, counter start 0 or 1, forward/reverse word
order, 64-bit, 32-bit-half, res53 and byte-swapped conversions, splitmix64 / murmur
fmix64 / MT19937 seed hashing, Skein-1.1 rotation constants) did **not** reproduce
those draws, so MATLAB's seed->key mapping remains unknown.

Consequently :class:`MatlabThreefryStream` is exact only where ground truth exists:

* ``Seed=1, Substream=1``: the first :data:`N_RECORDED` draws come from the recorded
  table (stored as doubles ``u`` with ``(2*pi)*u`` bit-identical to MATLAB's
  ``2*pi*rand``; ``u`` itself may differ from MATLAB's double by an ulp where the
  multiplication is many-to-one).  This covers WEC-Sim's most common configuration:
  ``phaseSeed = 1``, one wave direction, ``EqualEnergy`` with ``bem.count <= 500``.
* Anything else (other substreams, more draws, other seeds) falls back to a Threefry-4x64-20
  stream with the *assumed* layout key = [seed, 0, 0, 0], counter = [n, 0, 0, substream-1],
  ``u = (x + 0.5) * 2^-64`` (rounded to double, open interval).  This is deterministic,
  statistically sound, but **NOT MATLAB-identical**; a :class:`MatlabRNGWarning` is issued.
"""
from __future__ import annotations

import base64
import warnings

import numpy as np

__all__ = [
    "threefry4x64",
    "MatlabRNGWarning",
    "MatlabThreefryStream",
    "MatlabTwisterStream",
    "NumpyStream",
    "make_stream",
    "N_RECORDED",
    "recorded_threefry_seed1",
]

_U64 = np.uint64
# Threefry-4x64 rotation constants (Random123 / Skein 1.3)
_ROT_4x64 = ((14, 16), (52, 57), (23, 40), (5, 37), (25, 33), (46, 12), (58, 22), (32, 32))
_SKEIN_KS_PARITY = _U64(0x1BD11BDAA9FC1A22)


class MatlabRNGWarning(UserWarning):
    """Random numbers are reproducible but not guaranteed identical to MATLAB."""


def _rotl(x: np.ndarray, r: int) -> np.ndarray:
    return (x << _U64(r)) | (x >> _U64(64 - r))


def threefry4x64(counter, key, rounds: int = 20) -> np.ndarray:
    """Random123 ``threefry4x64_R(ctr, key)``.

    Parameters
    ----------
    counter : array-like (4, ...) of uint64
    key : array-like (4, ...) of uint64 (broadcast against ``counter[i]``)
    rounds : number of rounds (20 for MATLAB's 'threefry')

    Returns
    -------
    ndarray (4, ...) uint64
    """
    ctr = [np.asarray(c, dtype=_U64) for c in counter]
    k = [np.asarray(c, dtype=_U64) for c in key]
    if len(ctr) != 4 or len(k) != 4:
        raise ValueError("counter and key must have 4 words")
    with np.errstate(over="ignore"):
        ks = k + [_SKEIN_KS_PARITY ^ k[0] ^ k[1] ^ k[2] ^ k[3]]
        X = [ctr[i] + ks[i] for i in range(4)]
        for r in range(rounds):
            a, b = _ROT_4x64[r % 8]
            if r % 2 == 0:
                X[0] = X[0] + X[1]
                X[1] = _rotl(X[1], a) ^ X[0]
                X[2] = X[2] + X[3]
                X[3] = _rotl(X[3], b) ^ X[2]
            else:
                X[0] = X[0] + X[3]
                X[3] = _rotl(X[3], a) ^ X[0]
                X[2] = X[2] + X[1]
                X[1] = _rotl(X[1], b) ^ X[2]
            if r % 4 == 3:
                s = (r + 1) // 4
                for i in range(4):
                    X[i] = X[i] + ks[(s + i) % 5]
                X[3] = X[3] + _U64(s)
    return np.stack(np.broadcast_arrays(*X))


# First 500 uniforms of MATLAB RandStream('Threefry','Seed',1) (Substream 1), recovered from
# waves.phase in WEC-Sim_Applications/Passive_Yaw/PassiveYawRegression/IrrYaw_org.mat.
# little-endian float64, base64.
_RECORDED_SEED1_B64 = (
    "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"
    "iPDYPw=="
)
_RECORDED_SEED1 = np.frombuffer(base64.b64decode("".join(_RECORDED_SEED1_B64)), dtype="<f8").copy()
_RECORDED_SEED1.setflags(write=False)
N_RECORDED = int(_RECORDED_SEED1.size)


def recorded_threefry_seed1() -> np.ndarray:
    """The recorded MATLAB ``rng(1,'threefry')`` draws (read-only, length :data:`N_RECORDED`)."""
    return _RECORDED_SEED1


def _shape(args) -> tuple[int, ...]:
    """MATLAB ``rand`` size semantics: rand(n) -> n x n, rand(m,n), rand([m n])."""
    if len(args) == 1:
        a = args[0]
        if np.ndim(a) == 0:
            return (int(a), int(a))
        return tuple(int(x) for x in a)
    return tuple(int(x) for x in args)


class _StreamBase:
    def _next(self, n: int) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def rand(self, *size) -> np.ndarray:
        """MATLAB ``rand(size)``: draws consumed sequentially and filled column-major."""
        shp = _shape(size) if size else (1, 1)
        n = int(np.prod(shp))
        return self._next(n).reshape(shp, order="F")


class MatlabThreefryStream(_StreamBase):
    """``RandStream('Threefry','Seed',seed)`` with ``Substream = substream`` (1-based).

    See the module docstring for which draws are MATLAB-exact.
    """

    def __init__(self, seed: int = 0, substream: int = 1, warn: bool = True):
        if substream < 1:
            raise ValueError("Substream is 1-based")
        self.seed = int(seed)
        self.substream = int(substream)
        self.position = 0  # number of draws consumed
        self.warn = warn

    @property
    def _recorded(self) -> np.ndarray | None:
        if self.seed == 1 and self.substream == 1:
            return _RECORDED_SEED1
        return None

    def _fallback(self, start: int, n: int) -> np.ndarray:
        """Assumed-layout Threefry-4x64-20 draws ``start .. start+n-1`` (NOT MATLAB-exact)."""
        if n == 0:
            return np.zeros(0)
        first_block, last_block = start // 4, (start + n - 1) // 4
        blocks = np.arange(first_block, last_block + 1, dtype=_U64)
        zeros = np.zeros_like(blocks)
        key = [_U64(self.seed), _U64(0), _U64(0), _U64(0)]
        ctr = [blocks, zeros, zeros, zeros + _U64(self.substream - 1)]
        words = threefry4x64(ctr, key).T.ravel()  # block-major, word order 0..3
        off = start - 4 * first_block
        w = words[off:off + n]
        return (w.astype(np.float64) + 0.5) * 2.0**-64

    def _next(self, n: int) -> np.ndarray:
        start = self.position
        out = np.empty(n)
        rec = self._recorded
        n_exact = 0
        if rec is not None and start < rec.size:
            n_exact = min(n, rec.size - start)
            out[:n_exact] = rec[start:start + n_exact]
        if n_exact < n:
            if self.warn:
                warnings.warn(
                    f"MATLAB Threefry stream (Seed={self.seed}, Substream={self.substream}): draws "
                    f"{start + n_exact + 1}..{start + n} are generated with an assumed key/counter "
                    "layout and are NOT identical to MATLAB (only Seed=1/Substream=1 draws 1.."
                    f"{N_RECORDED} are known). Results are reproducible but phases differ from "
                    "WEC-Sim.",
                    MatlabRNGWarning,
                    stacklevel=3,
                )
            out[n_exact:] = self._fallback(start + n_exact, n - n_exact)
        self.position += n
        return out

    def is_exact(self, n: int) -> bool:
        """True if the next ``n`` draws are known to be MATLAB-identical."""
        rec = self._recorded
        return rec is not None and self.position + n <= rec.size


class MatlabTwisterStream(_StreamBase):
    """``rng(seed,'twister')`` -- ``numpy.random.RandomState(seed).random_sample``.

    MATLAB maps seed 0 (``rng default``) to MT19937's default seed 5489; this reproduces the
    documented ``rand(1,4) = 0.8147 0.9058 0.1270 0.9134``.
    """

    def __init__(self, seed: int = 0):
        self.seed = int(seed)
        self._rs = np.random.RandomState(5489 if self.seed == 0 else self.seed)

    def _next(self, n: int) -> np.ndarray:
        return self._rs.random_sample(n)


class NumpyStream(_StreamBase):
    """numpy ``default_rng(seed)`` (PCG64); ``seed=None`` -> OS entropy (like ``rng('shuffle')``)."""

    def __init__(self, seed: int | None = None):
        self._g = np.random.default_rng(seed)

    def _next(self, n: int) -> np.ndarray:
        return self._g.random(n)


def make_stream(mode: str, phaseSeed: int):
    """Build the stream WEC-Sim's ``setWavePhase`` would use.

    ``mode``: 'matlab-threefry' (current WEC-Sim: Seed=1, Substream=phaseSeed),
    'matlab-twister' (older WEC-Sim: ``rng(phaseSeed)``), or 'numpy' (default_rng(phaseSeed)).
    ``phaseSeed == 0`` mirrors ``rng('shuffle')``: a non-reproducible stream.
    """
    if phaseSeed == 0:
        return NumpyStream(None)
    mode = mode.lower()
    if mode == "matlab-threefry":
        return MatlabThreefryStream(seed=1, substream=int(phaseSeed))
    if mode == "matlab-twister":
        return MatlabTwisterStream(int(phaseSeed))
    if mode == "numpy":
        return NumpyStream(int(phaseSeed))
    raise ValueError(f"unknown rngMode {mode!r}; use 'matlab-threefry', 'matlab-twister' or 'numpy'")
