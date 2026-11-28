"""Independent higher-order reference model of the residence (12 thermal states).

Used (i) to check the reduced 2R2C prediction model and (ii) as an alternative 'true plant' with
structural, not only parametric, mismatch.  The construction is the one assumed in Section 2.3 of the paper:

  opaque envelope, 270 m2, outside -> inside
      cement plaster 15 mm | EPS insulation 50 mm | fired-brick masonry 200 mm | cement plaster 15 mm
  glazing 12 m2 (U = 5.5 W/m2K) + infiltration 0.25 ACH of 390 m3  ->  direct air-to-air conductance
  indoor air node (390 m3 of air)  +  furniture / internal-partition node
  exterior film h_o = 17 W/m2K driven by the sol-air temperature; interior film h_i = 8 W/m2K
  sensible gains: 30 % convective to air, 70 % radiative/absorbed by furniture & partitions
  cooling is delivered to the air node.

Each layer is discretised with finite volumes (plaster 1, EPS 2, brick 6, plaster 1 nodes).  The model is
linear and time-invariant; it is discretised exactly with a zero-order hold, like the 2R2C model.
States: x = [T_air, T_furn, T_wall_1 (outer) ... T_wall_10 (inner)], inputs u = Q_c, d = [T_u, T_sa, Q_gain].
"""
import numpy as np
from scipy.linalg import expm

A_OP = 270.0               # m2 opaque area
LAYERS = [                 # thickness m, k W/mK, rho kg/m3, c J/kgK, nodes
    (0.015, 0.72, 1860.0, 840.0, 1),
    (0.050, 0.035, 20.0, 1450.0, 2),
    (0.200, 0.80, 1800.0, 840.0, 6),
    (0.015, 0.72, 1860.0, 840.0, 1),
]
H_O, H_I = 17.0, 8.0       # W/m2K
H_WIN = 100.0              # W/K glazing + infiltration
C_AIR = 390.0 * 1.2 * 1005.0          # J/K
C_FURN = 2.5e6                        # J/K furniture + internal partitions
H_FURN = 1.6e3                        # W/K furniture/partition surfaces to air (200 m2 x 8 W/m2K)
F_CONV = 0.30                         # convective share of sensible gains


def build_continuous():
    """Return A, B, E (per hour, temperatures in degC, heat in kW) and node labels."""
    # wall nodes
    cap, res = [], []                  # node capacities (J/K) and half-cell resistances (K/W per node)
    for (L, k, rho, c, n) in LAYERS:
        dx = L / n
        for _ in range(n):
            cap.append(rho * c * dx * A_OP)
            res.append(dx / (2 * k * A_OP))
    nw = len(cap)
    n = 2 + nw
    G = np.zeros((n, n))               # conductance matrix, W/K
    # wall internal links
    for i in range(nw - 1):
        g = 1.0 / (res[i] + res[i + 1])
        a, b = 2 + i, 3 + i
        G[a, b] += g; G[b, a] += g; G[a, a] -= g; G[b, b] -= g
    # inner wall surface to air
    g_in = 1.0 / (res[-1] + 1.0 / (H_I * A_OP))
    a = 2 + nw - 1
    G[a, 0] += g_in; G[0, a] += g_in; G[a, a] -= g_in; G[0, 0] -= g_in
    # furniture to air
    G[0, 1] += H_FURN; G[1, 0] += H_FURN; G[0, 0] -= H_FURN; G[1, 1] -= H_FURN
    # air to outdoor (glazing + infiltration), outer wall node to sol-air
    G[0, 0] -= H_WIN
    g_out = 1.0 / (1.0 / (H_O * A_OP) + res[0])
    G[2, 2] -= g_out
    C = np.array([C_AIR, C_FURN] + cap)
    A = (G / C[:, None]) * 3600.0                      # 1/h
    B = np.zeros((n, 1)); B[0, 0] = -1000.0 * 3600.0 / C_AIR          # kW -> K/h
    E = np.zeros((n, 3))
    E[0, 0] = H_WIN * 3600.0 / C_AIR                                  # T_u
    E[2, 1] = g_out * 3600.0 / C[2]                                   # T_sa
    E[0, 2] = F_CONV * 1000.0 * 3600.0 / C_AIR                        # Q_gain kW
    E[1, 2] = (1 - F_CONV) * 1000.0 * 3600.0 / C_FURN
    return A, B, E, C


def discrete(dt):
    A, B, E, _ = build_continuous()
    n = A.shape[0]
    M = np.zeros((n + 4, n + 4))
    M[:n, :n] = A; M[:n, n:n + 1] = B; M[:n, n + 1:] = E
    Md = expm(M * dt)
    return Md[:n, :n], Md[:n, n:n + 1], Md[:n, n + 1:]


def summary():
    A, B, E, C = build_continuous()
    tau = np.sort(-1.0 / np.linalg.eigvals(A).real)
    # steady-state opaque U-value
    R_tot = 1 / H_O + sum(L / k for (L, k, *_r) in LAYERS) + 1 / H_I
    return dict(U_opaque=1 / R_tot, UA_opaque_kW=A_OP / R_tot / 1000, UA_total_kW=(A_OP / R_tot + H_WIN) / 1000,
                C_total_MJ=C.sum() / 1e6, C_wall_MJ=C[2:].sum() / 1e6, tau_h=tau)


def initial_state(T_in=25.0, T_out=30.0):
    n = 2 + sum(l[4] for l in LAYERS)
    x = np.empty(n)
    x[0] = x[1] = T_in
    x[2:] = np.linspace(T_out, T_in + 1.0, n - 2)
    return x


if __name__ == '__main__':
    for k, v in summary().items():
        print(k, np.round(v, 3))
