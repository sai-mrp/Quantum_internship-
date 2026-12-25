"""
Project: Q-RouteDRC — Quantum-Ising Formulation & QAOA Verification
         for SkyWater 130nm Macro Halo Spacing (Standalone Split Module)
Author: P. Sai Praneeth
Track: Intermediate Level (Quantum Computing Virtual Internship)
Note: Upgraded from the group base QUBO formulation (original by mr.p)
      with explicit QUBO-to-Ising mapping, connected 6-qubit QAOA optimization
      on Qiskit AerSimulator, angle normalization, and classical DRC post-check.

Run locally or in Google Colab:
    pip install qiskit qiskit-aer numpy scipy
    python quantum_drc_verifier.py
"""

import math
import itertools
from typing import Dict, Tuple, List

import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator


class QuantumDRCVerifier:
    """QUBO & Ising halo-spacing verifier for SkyWater 130nm macro floorplanning."""

    def __init__(
        self,
        core_w: int = 7,
        core_h: int = 7,
        pitch_um: float = 10.0,
        halo_um: float = 10.0,
    ):
        self.core_w = core_w
        self.core_h = core_h
        self.pitch_um = pitch_um
        self.halo_um = halo_um
        self.halo_grid = int(math.ceil(halo_um / pitch_um))
        self.blocks: List[Tuple[str, int, int]] = []
        self.var_map: Dict[Tuple[int, int, int], int] = {}
        self.rev_map: Dict[int, Tuple[int, int, int]] = {}

    def add_block(self, name: str, width_um: float, height_um: float):
        w = max(1, int(math.ceil(width_um / self.pitch_um)))
        h = max(1, int(math.ceil(height_um / self.pitch_um)))
        self.blocks.append((name, w, h))

    def build_drc_qubo(
        self,
        lambda_alloc: float = 150.0,
        lambda_drc: float = 400.0,
        boundary_halo: bool = False,
    ):
        self.var_map.clear()
        self.rev_map.clear()
        margin = self.halo_grid if boundary_halo else 0

        idx = 0
        for b_idx, (_, w, h) in enumerate(self.blocks):
            for x in range(margin, self.core_w - w - margin + 1):
                for y in range(margin, self.core_h - h - margin + 1):
                    self.var_map[(b_idx, x, y)] = idx
                    self.rev_map[idx] = (b_idx, x, y)
                    idx += 1

        Q: Dict[Tuple[int, int], float] = {}
        alloc_keys, drc_keys = set(), set()
        const = 0.0

        def add_q(i: int, j: int, val: float, bucket: set):
            lo, hi = (i, j) if i <= j else (j, i)
            Q[(lo, hi)] = Q.get((lo, hi), 0.0) + val
            bucket.add((lo, hi))

        # 1. One-hot unique site allocation per macro
        for b_idx in range(len(self.blocks)):
            b_vars = [v for (b, _, _), v in self.var_map.items() if b == b_idx]
            const += lambda_alloc
            for vi in b_vars:
                add_q(vi, vi, -lambda_alloc, alloc_keys)
            for vi, vj in itertools.combinations(b_vars, 2):
                add_q(vi, vj, 2.0 * lambda_alloc, alloc_keys)

        # 2. Pairwise inter-macro halo spacing penalty (10 um PDN halo default)
        for vi in range(idx):
            b1, x1, y1 = self.rev_map[vi]
            w1 = self.blocks[b1][1] + self.halo_grid
            h1 = self.blocks[b1][2] + self.halo_grid
            for vj in range(vi + 1, idx):
                b2, x2, y2 = self.rev_map[vj]
                if b1 == b2:
                    continue
                w2 = self.blocks[b2][1] + self.halo_grid
                h2 = self.blocks[b2][2] + self.halo_grid
                x_coll = not (x1 + w1 <= x2 or x2 + w2 <= x1)
                y_coll = not (y1 + h1 <= y2 or y2 + h2 <= y1)
                if x_coll and y_coll:
                    add_q(vi, vj, lambda_drc, drc_keys)

        stats = {
            "n_qubits": idx,
            "n_alloc_terms": len(alloc_keys),
            "n_drc_terms": len(drc_keys),
            "n_total_terms": len(Q),
            "boundary_halo_um": margin * self.pitch_um,
        }
        return Q, const, stats

    def decode_and_verify(self, bitstring: str) -> Dict:
        """Decode little-endian Qiskit bitstring and run actual classical DRC check."""
        x = [int(ch) for ch in bitstring[::-1]]
        placements = {}
        alloc_violations = []

        for b_idx, (name, w, h) in enumerate(self.blocks):
            chosen = [
                (px, py)
                for (b, px, py), v in self.var_map.items()
                if b == b_idx and x[v] == 1
            ]
            if len(chosen) != 1:
                alloc_violations.append((name, len(chosen)))
            if chosen:
                placements[name] = (chosen[0][0], chosen[0][1], w, h)

        drc_violations = []
        min_gap_um = None
        names = list(placements.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                n1, n2 = names[i], names[j]
                x1, y1, w1, h1 = placements[n1]
                x2, y2, w2, h2 = placements[n2]
                dx = max(x2 - (x1 + w1), x1 - (x2 + w2), 0)
                dy = max(y2 - (y1 + h1), y1 - (y2 + h2), 0)
                gap_um = max(dx, dy) * self.pitch_um
                if min_gap_um is None or gap_um < min_gap_um:
                    min_gap_um = gap_um
                x_coll = not (x1 + w1 + self.halo_grid <= x2 or x2 + w2 + self.halo_grid <= x1)
                y_coll = not (y1 + h1 + self.halo_grid <= y2 or y2 + h2 + self.halo_grid <= y1)
                if x_coll and y_coll:
                    drc_violations.append((n1, n2, gap_um))

        return {
            "bitstring": bitstring,
            "placements": placements,
            "alloc_violations": alloc_violations,
            "drc_violations": drc_violations,
            "min_gap_um": min_gap_um,
            "is_clean": (len(alloc_violations) == 0) and (len(drc_violations) == 0),
        }

    def find_clean_placement_classical(self) -> Dict[str, Tuple[int, int, int, int]]:
        """Backtracking solver to confirm a DRC-clean layout exists for larger QUBOs."""
        placed = []
        sites_per_block = [
            [(px, py) for (b, px, py) in self.var_map.keys() if b == b_idx]
            for b_idx in range(len(self.blocks))
        ]

        def collides(x1, y1, w1, h1, x2, y2, w2, h2):
            return (not (x1 + w1 + self.halo_grid <= x2 or x2 + w2 + self.halo_grid <= x1)
                    and not (y1 + h1 + self.halo_grid <= y2 or y2 + h2 + self.halo_grid <= y1))

        def backtrack(b_idx: int) -> bool:
            if b_idx == len(self.blocks):
                return True
            _, w, h = self.blocks[b_idx]
            for (px, py) in sites_per_block[b_idx]:
                if all(not collides(px, py, w, h, ox, oy, ow, oh) for (_, ox, oy, ow, oh) in placed):
                    placed.append((b_idx, px, py, w, h))
                    if backtrack(b_idx + 1):
                        return True
                    placed.pop()
            return False

        if not backtrack(0):
            return {}
        return {self.blocks[b][0]: (px, py, w, h) for (b, px, py, w, h) in placed}


def qubo_energy(x: List[int], Q: Dict[Tuple[int, int], float], const: float) -> float:
    return const + sum(v * x[i] if i == j else v * x[i] * x[j] for (i, j), v in Q.items())


def qubo_to_ising(Q: Dict[Tuple[int, int], float], const: float, n_qubits: int):
    """Map binary QUBO (x in {0,1}) to Ising (z in {+1,-1}) via x_i = (1 - z_i)/2."""
    offset = const
    h: Dict[int, float] = {i: 0.0 for i in range(n_qubits)}
    J: Dict[Tuple[int, int], float] = {}
    for (i, j), val in Q.items():
        if i == j:
            offset += val / 2.0
            h[i] -= val / 2.0
        else:
            offset += val / 4.0
            h[i] -= val / 4.0
            h[j] -= val / 4.0
            lo, hi = (i, j) if i < j else (j, i)
            J[(lo, hi)] = J.get((lo, hi), 0.0) + val / 4.0
    h = {i: v for i, v in h.items() if abs(v) > 1e-12}
    J = {k: v for k, v in J.items() if abs(v) > 1e-12}
    return h, J, offset


def build_qaoa_circuit(n_qubits, h_n, J_n, gammas, betas):
    qc = QuantumCircuit(n_qubits)
    qc.h(range(n_qubits))
    for gamma, beta in zip(gammas, betas):
        for i, hi in h_n.items():
            qc.rz(2.0 * gamma * hi, i)
        for (i, j), Jij in J_n.items():
            qc.rzz(2.0 * gamma * Jij, i, j)
        for i in range(n_qubits):
            qc.rx(2.0 * beta, i)
    qc.measure_all()
    return qc


if __name__ == "__main__":
    # 1. Full 7x7 (70 x 70 um) formulation
    v_full = QuantumDRCVerifier(core_w=7, core_h=7, pitch_um=10.0, halo_um=10.0)
    v_full.add_block("u_basis_matcher", 20.0, 20.0)
    v_full.add_block("u_phase_oracle", 20.0, 20.0)
    v_full.add_block("u_syndrome_alu", 20.0, 20.0)

    Q_full, const_full, st_full = v_full.build_drc_qubo(boundary_halo=False)
    h_full, J_full, off_full = qubo_to_ising(Q_full, const_full, st_full["n_qubits"])
    print(f"7x7 QUBO: {st_full['n_qubits']} qubits | {st_full['n_alloc_terms']} alloc + "
          f"{st_full['n_drc_terms']} DRC = {st_full['n_total_terms']} entries")
    print(f"7x7 Ising: {len(h_full)} h terms, {len(J_full)} J terms, offset={off_full:.1f}")

    # Optional perimeter-safe boundary halo comparison
    _, _, st_bh = v_full.build_drc_qubo(boundary_halo=True)
    print(f"If outer 10 um boundary halo enabled: {st_bh['n_qubits']} qubits, {st_bh['n_drc_terms']} DRC terms")

    # Restore default and verify classical solution
    Q_full, const_full, _ = v_full.build_drc_qubo(boundary_halo=False)
    sol_7x7 = v_full.find_clean_placement_classical()
    bvec = ["0"] * len(v_full.rev_map)
    for b_idx, (name, _, _) in enumerate(v_full.blocks):
        px, py, _, _ = sol_7x7[name]
        bvec[v_full.var_map[(b_idx, px, py)]] = "1"
    chk_7x7 = v_full.decode_and_verify("".join(bvec[::-1]))
    print(f"Classical 7x7 check: clean={chk_7x7['is_clean']}, min_gap={chk_7x7['min_gap_um']:.1f} um")

    # 2. Connected 3x1 (6-qubit) QAOA on AerSimulator
    v_qaoa = QuantumDRCVerifier(core_w=3, core_h=1, pitch_um=10.0, halo_um=10.0)
    v_qaoa.add_block("u_macro_A", 10.0, 10.0)
    v_qaoa.add_block("u_macro_B", 10.0, 10.0)
    Q_s, const_s, st_s = v_qaoa.build_drc_qubo(lambda_alloc=150.0, lambda_drc=400.0)
    h_s, J_s, off_s = qubo_to_ising(Q_s, const_s, st_s["n_qubits"])

    scale = max(max(abs(v) for v in h_s.values()), max(abs(v) for v in J_s.values()))
    h_n = {i: v / scale for i, v in h_s.items()}
    J_n = {k: v / scale for k, v in J_s.items()}

    sim = AerSimulator()
    p_layers, shots_opt, rng = 2, 512, np.random.default_rng(42)
    init_list = [np.array([0.5, 1.0, 0.5, 0.3])] + [
        np.concatenate([rng.uniform(0.2, 1.8, p_layers), rng.uniform(0.15, 1.2, p_layers)])
        for _ in range(4)
    ]
    best_e, best_p = float("inf"), None
    for x0 in init_list:
        def obj(params):
            qc = build_qaoa_circuit(6, h_n, J_n, params[:p_layers], params[p_layers:])
            cnts = sim.run(qc, shots=shots_opt, seed_simulator=42).result().get_counts()
            return sum(qubo_energy([int(c) for c in bs[::-1]], Q_s, const_s) * v for bs, v in cnts.items()) / shots_opt
        res = minimize(obj, x0, method="COBYLA", options={"maxiter": 80, "rhobeg": 0.35})
        if res.fun < best_e:
            best_e, best_p = res.fun, res.x

    opt_qc = transpile(build_qaoa_circuit(6, h_n, J_n, best_p[:p_layers], best_p[p_layers:]), sim)
    counts = sim.run(opt_qc, shots=2048, seed_simulator=123).result().get_counts()
    clean_measured = {bs: cnt for bs, cnt in counts.items() if v_qaoa.decode_and_verify(bs)["is_clean"]}
    clean_total = sum(clean_measured.values())
    best_clean_bs = max(clean_measured, key=clean_measured.get)
    print(f"QAOA DRC-clean rate: {clean_total}/2048 = {clean_total/2048*100:.2f}% | Best clean: |{best_clean_bs}>")
