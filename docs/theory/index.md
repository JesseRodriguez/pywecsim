# Theory: equations of motion

This page describes the equations pywecsim integrates and how they reproduce what WEC-Sim's
Simulink/Simscape model computes. Notation: \(x = [x\;y\;z\;\phi\;\theta\;\psi]\) is the body
displacement, \(v\) the velocity, \(a\) the acceleration, all 6-vectors in WEC-Sim's DOF order
(surge, sway, heave, roll, pitch, yaw), resolved in world axes, with moments about the
instantaneous centre of gravity. \(t\) is absolute simulation time and \(h\) = `simu.dt`.

## Cummins' equation, WEC-Sim style

For each hydrodynamic body WEC-Sim solves the Cummins equation with the BEM coefficients:

\[
\bigl(M + A_\infty\bigr)\,a(t) = F_{exc}(t) - \int_0^{t} K(t-\tau)\,v(\tau)\,d\tau
 - F_{rest}(x) - F_{MV}(v) - F_{LD}(v) + F_{PTO} + F_{con} + F_{moor} + \dots
\]

The body block assembles the hydrodynamic part as a force bus whose sum is

\[
F_{total} = F_{exc} - F_{rad} - F_{am} - F_{rest} - F_{MV} - F_{LD}
\]

Every component except excitation is a *reaction*, positive when it opposes the motion. PTO,
constraint, mooring and cable forces are applied by other blocks and are not in \(F_{total}\).
Simscape does **not** apply gravity. Gravity and buoyancy are both inside \(F_{rest}\).

| Term | Model | pywecsim |
|---|---|---|
| \(F_{exc}\) | \(R(t)\,[F_{lin} + F_{nlFK} + F_{2nd}]\) | `core.hydro.Excitation`, nonlinear FK and QTF plugins |
| \(F_{rad}\) | \(B(\omega)v\), convolution, state space or FIR | `core.hydro.ConvolutionRadiation`, `StateSpaceRadiation` |
| \(F_{am}\) | \(A_{adj}\,\hat a(t)\), delayed acceleration (see below) | `WecSimModel.delayed_acc` |
| \(F_{rest}\) | \(K_{hs}(x - x_{cg,BEM}) + [0,0,mg-\rho g V, \text{buoyancy moment}]\) | `BodyModel`, `NonlinearHydroPlugin` |
| \(F_{MV}\) | \(D_{quad}\,(v\circ\lvert v\rvert) - F_{Morison}\) | `BodyModel`, `MorisonPlugin` |
| \(F_{LD}\) | \(C_{lin}\,v\) | `BodyModel` |

### Excitation and ramp

\[
R(t) = \begin{cases}\tfrac12\bigl(1-\cos(\pi t/T_r)\bigr) & t < T_r\\ 1 & t \ge T_r\end{cases}
\qquad T_r = \texttt{simu.rampTime}
\]

Regular waves: \(F_{lin} = A^2 X_{md} + A\,[\Re X\cos(\omega t+\varphi_d) - \Im X\sin(\omega t+\varphi_d)]\).
Irregular waves:

\[
F_{lin} = \sum_j\sum_i \Bigl[X_{md,ij}\,S_i\,s_j\,d\omega_i + \sqrt{2 S_i s_j\, d\omega_i}\,
\bigl(\Re X_{ij}\cos(\omega_i t + \varphi_{ij}) - \Im X_{ij}\sin(\omega_i t+\varphi_{ij})\bigr)\Bigr]
\]

where \(s_j\) is the directional spread and \(\varphi_{ij}\) the random phase plus, with
`largeXYDisplacement`, the displacement phase \(-k_i(x\cos\beta_j + y\sin\beta_j)\). In WEC-Sim's
notation `waves.amplitude` stores \(2S_i\). Excitation coefficients are interpolated with
MATLAB's `interp1(...,'spline')` (not-a-knot) for a single BEM heading and linear `interp2` for
several headings.

### Radiation: convolution with pchip extrapolation

The memory term is evaluated in a **discrete** block at `simu.cicDt`:

\[
F_{rad}(t_n) = \operatorname{trapz}_{\tau \in [0,\,T_c]}\; \sum_j K_{ij}(\tau)\, v_j(t_n-\tau),
\qquad T_c = \texttt{simu.cicEndTime}
\]

\(K\) is pre-interpolated onto `cicTime = 0:cicDt:cicEndTime` with a not-a-knot spline, and the
velocity history before \(t=0\) is zero. Between major steps the solver needs the force at
Runge–Kutta stage times. WEC-Sim's `extrapFrad.m` evaluates
`interp1(tHist, FHist, t, 'pchip', 'extrap')` through the last three discrete values, and
pywecsim does exactly the same (`scipy.interpolate.PchipInterpolator` uses the same
Fritsch–Carlson slopes). This detail alone is worth an order of magnitude in agreement.

Alternatives: **state space** \(\dot x_r = A_r x_r + B_r v,\; F_{rad} = C_r x_r\), assembled
from BEMIO's per-(i, j) realisations and integrated with the body states; **FIR**
\(F = \texttt{cicDt}\sum_k K_k v_{n-k+1}\) (rectangle rule, held between samples); and **constant
coefficients** \(B(\omega)v\) for `noWave`/`regular` waves.

## Added mass and the algebraic loop

Simscape cannot take an acceleration-dependent force without an algebraic loop, so WEC-Sim
(`bodyClass.adjustMassMatrix`) splits the added-mass matrix:

\[
\Delta M = \operatorname{diag}\bigl(\alpha(A_{11}+A_{22}+A_{33})\,I_3,\;
\bigl[A_{44}, A_{55}, A_{66}\bigr] + \text{products}\bigr),\qquad \alpha = \texttt{adjMassFactor} = 2
\]

\[
M_{sim} = M + \Delta M,\qquad A_{adj} = A - \Delta M,\qquad
M_{sim}\,a(t) = F_{other}(t) - A_{adj}\,\hat a(t)
\]

\(\hat a(t)\) is the acceleration passed through a **Transport Delay of \(10^{-7}\) s**. With a
fixed step, Simulink's `rt_TDelayInterpolate` makes it a linear extrapolation from the last two
stored major-step accelerations (\(\delta = 10^{-7}/h\)):

| Evaluation | \(\hat a\) |
|---|---|
| major output at \(t_n\) (also RK stage 1) | \(a_{n-1} + (a_{n-1} - a_{n-2})(1-\delta)\) |
| RK stages 2, 3 at \(t_n + h/2\) | \(a_n + (a_n - a_{n-1})(\tfrac12-\delta)\) |
| RK stage 4 at \(t_n + h\) | \(a_n + (a_n - a_{n-1})(1-\delta)\) |

pywecsim reproduces this predictor exactly (`simu.addedMassMethod = 'wecsim'`). Solving the
implicit equation \((M + A)a = F\) instead differs by an effective-mass error of order
\(\lvert A_{adj}\rvert(\omega h)^2\), up to ~1 % at \(\omega h \approx 0.08\). That is the
`'implicit'` option. WEC-Sim then post-processes `forceAddedMass`/`forceTotal` (see
[Outputs](../user-guide/outputs.md#added-mass-force-quirk)).

## Rigid multibody dynamics without Simscape

`wecsim.core.multibody` replaces Simscape Multibody with a **minimal-coordinate** formulation:

- Bodies form a kinematic **tree** rooted at the world. Each body has one inboard joint (a
  WEC-Sim constraint or PTO), built from primitives: prismatic `P`, revolute `R` and spherical
  `S` (unit quaternion), applied in Simscape's order (translations, then rotations).
- Generalized coordinates \(q\) and speeds \(u\) give the body velocities \(V = J(q)\,u\) and
  accelerations \(\dot V = J\dot u + b(q,u)\). The equations of motion are

\[
J^\top M_b J\,\dot u = J^\top\bigl(F_{body} - M_b\, b - g_{gyro}\bigr) + Q_{joint}
\]

  where \(M_b\) holds the (adjusted) body masses and inertias (plus \(A_\infty\) in implicit
  mode), \(g_{gyro} = \omega\times I\omega\), and \(Q_{joint}\) the PTO spring/damper,
  actuation and hard-stop forces on the joint coordinates.
- Joint reaction wrenches (`forceConstraint`, `forceTotal` of PTOs) are recovered from the
  Newton–Euler balance of the subtree, as base-on-follower wrenches in the base frame, matching
  Simscape's `BaseOnFollower` sensing.

### Closed loops

When constraints/PTOs form a closed chain (a body reachable from the world along two paths),
the extra joints become **cut joints**. Their kinematic conditions \(G(q)\,\dot u = \gamma\) are
added with Lagrange multipliers:

\[
\begin{bmatrix} J^\top M_b J & G^\top \\ G & 0\end{bmatrix}
\begin{bmatrix}\dot u\\ -\lambda\end{bmatrix} =
\begin{bmatrix} \text{rhs} \\ \gamma - 2\alpha\,\dot e - \beta^2 e\end{bmatrix}
\]

with **Baumgarte stabilisation** of the position/velocity drift \(e\),
\(\alpha = \beta = 1/(2h)\). Joint-to-joint connections (a PTO whose base is another
constraint's follower frame, e.g. `base='constraint(1)'`) use a nearly massless (1e-3 kg)
virtual frame body.

## Time integration with Simulink semantics

```mermaid
sequenceDiagram
    participant I as integrator (ode4)
    participant M as WecSimModel
    participant P as plugins / discrete blocks
    loop every major step t_n
        I->>M: major_update(t_n, x_n)
        M->>P: discrete updates (CIC sample, Memory, ZOH Morison/nonlinear, MoorDyn step)
        M->>M: outputs at t_n, log every dtOut, store a_n for the transport delay
        I->>M: deriv(t_n, x_n)            [k1]
        I->>M: deriv(t_n + h/2, ...)      [k2, k3: discrete outputs held, CIC pchip-extrapolated]
        I->>M: deriv(t_n + h, ...)        [k4]
        I->>I: x_{n+1} = x_n + h/6 (k1 + 2k2 + 2k3 + k4)
    end
```

Discrete blocks (convolution at `cicDt`, Morison at `morisonDt`, nonlinear hydro at
`nonlinearDt`, PTO-Sim discrete integrators, controller `Memory` blocks, MoorDyn calls) update
only at major steps. Continuous blocks are re-evaluated at every stage. This is the mechanism
behind the 0.03–0.1 % [agreement](../validation.md). Details of every block are in the
[Simulink mapping](simulink-mapping.md).
