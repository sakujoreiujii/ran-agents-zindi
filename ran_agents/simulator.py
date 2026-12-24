"""Synthetic 24-cell urban/suburban 5G RAN simulator with 6 realistic fault scenarios.

Designed to mirror the closed-loop simulation paradigm of the Zindi ITU
AI Agents for RAN Challenge (GiuliaAPI-compatible concept with explicit
simulation budget tracking and deterministic physics-inspired KPI calculation).
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Tuple

from .models import Alarm, CellConfig, CellKPI, OptimizationAction, ScenarioSpec, SimulationBudget

# 8 gNodeB sites x 3 sectors = 24 cells (4 urban sites, 4 suburban sites)
SITE_LAYOUT = [
    ("SITE-01", "urban", 0, 0),
    ("SITE-02", "urban", 1, 0),
    ("SITE-03", "urban", 0, 1),
    ("SITE-04", "urban", 1, 1),
    ("SITE-05", "suburban", 2, 0),
    ("SITE-06", "suburban", 2, 1),
    ("SITE-07", "suburban", 0, 2),
    ("SITE-08", "suburban", 1, 2),
]

SCENARIOS: Dict[str, ScenarioSpec] = {
    "sleeping_cell": ScenarioSpec(
        scenario_id="sleeping_cell",
        title="Silent Sleeping Cell (Urban Macro)",
        description="CELL-04 enters a silent radio lockup with near-zero UEs, -18 dB RSRP drop, and neighbor PRB spillover.",
        time_of_day="day",
        ground_truth_fault="sleeping_cell",
        ground_truth_cells=["CELL-04"],
    ),
    "stadium_prb_surge": ScenarioSpec(
        scenario_id="stadium_prb_surge",
        title="Stadium Event PRB Congestion",
        description="Urban cluster CELL-01..03 hits >94% PRB utilization during a stadium surge; neighbors CELL-07..09 have spare capacity.",
        time_of_day="day",
        ground_truth_fault="prb_congestion",
        ground_truth_cells=["CELL-01", "CELL-02", "CELL-03"],
    ),
    "pci_collision": ScenarioSpec(
        scenario_id="pci_collision",
        title="PCI Collision Between Adjacent Sectors",
        description="Suburban neighbors CELL-14 and CELL-17 share PCI=128, triggering SINR collapse and handover failure spikes.",
        time_of_day="day",
        ground_truth_fault="pci_conflict",
        ground_truth_cells=["CELL-14", "CELL-17"],
    ),
    "backhaul_jitter": ScenarioSpec(
        scenario_id="backhaul_jitter",
        title="F1-U / Xn Backhaul Transport Jitter",
        description="Suburban transport ring on CELL-19 and CELL-20 suffers 44 ms jitter, requiring RF traffic offload and transport escalation.",
        time_of_day="day",
        ground_truth_fault="backhaul_jitter",
        ground_truth_cells=["CELL-19", "CELL-20"],
    ),
    "antenna_mistilt": ScenarioSpec(
        scenario_id="antenna_mistilt",
        title="RET Antenna Electrical Mis-Tilt",
        description="Urban sector CELL-06 drifts to 15 deg electrical down-tilt (optimal 6 deg), creating a coverage hole and high call drop.",
        time_of_day="day",
        ground_truth_fault="coverage_hole_mistilt",
        ground_truth_cells=["CELL-06"],
    ),
    "night_energy_saving": ScenarioSpec(
        scenario_id="night_energy_saving",
        title="Night-Time Low-Traffic Energy Optimization",
        description="At 03:00 local, suburban cells CELL-13..24 sit below 9% PRB while drawing full radio power; safe carrier sleep cuts energy.",
        time_of_day="night",
        ground_truth_fault="energy_waste_night",
        ground_truth_cells=[
            "CELL-14",
            "CELL-15",
            "CELL-17",
            "CELL-18",
            "CELL-20",
            "CELL-21",
            "CELL-23",
            "CELL-24",
        ],
    ),
}


class RANSimulator:
    """Deterministic 24-cell 5G/LTE RAN simulator with snapshot/rollback support."""

    def __init__(self, scenario_id: Optional[str] = None, budget: Optional[SimulationBudget] = None) -> None:
        self.time_of_day: str = "day"
        self.scenario_id: Optional[str] = None
        self.budget: SimulationBudget = budget or SimulationBudget(max_simulations=12)
        self.cells: Dict[str, CellConfig] = {}
        self._fault_state: Dict[str, Dict[str, Any]] = {}
        self._base_traffic: Dict[str, float] = {}
        self._build_default_topology()
        if scenario_id:
            self.load_scenario(scenario_id)

    def _build_default_topology(self) -> None:
        self.cells.clear()
        self._fault_state.clear()
        self._base_traffic.clear()

        cell_num = 1
        site_to_cells: Dict[str, List[str]] = {}
        for site_id, zone, q, r in SITE_LAYOUT:
            site_cells: List[str] = []
            for sector in range(3):
                cid = f"CELL-{cell_num:02d}"
                azimuth = sector * 120
                # Distinct conflict-free PCIs spaced by 9
                pci = 100 + cell_num * 9
                cfg = CellConfig(
                    cell_id=cid,
                    site_id=site_id,
                    sector=sector,
                    zone=zone,
                    azimuth_deg=azimuth,
                    pci=pci,
                    electrical_tilt_deg=6.0 if zone == "urban" else 5.0,
                    tx_power_dbm=43.0 if zone == "urban" else 44.0,
                    handover_hysteresis_db=3.0,
                    handover_ttt_ms=160,
                    cio_offset_db=0.0,
                    carrier_sleep_enabled=False,
                    neighbor_ids=[],
                    grid_q=q,
                    grid_r=r,
                )
                self.cells[cid] = cfg
                self._fault_state[cid] = {
                    "sleeping_fault": False,
                    "traffic_multiplier": 1.0,
                    "backhaul_jitter_fault_ms": 0.0,
                    "ret_drift_alarm": False,
                }
                self._base_traffic[cid] = 48.0 if zone == "urban" else 34.0
                site_cells.append(cid)
                cell_num += 1
            site_to_cells[site_id] = site_cells

        # Build neighbor graph: intra-site sectors + adjacent sites (Manhattan distance <= 1)
        site_coords = {s[0]: (s[2], s[3]) for s in SITE_LAYOUT}
        for cid, cfg in self.cells.items():
            neighbors = [other for other in site_to_cells[cfg.site_id] if other != cid]
            q1, r1 = site_coords[cfg.site_id]
            for other_site, (q2, r2) in site_coords.items():
                if other_site == cfg.site_id:
                    continue
                if abs(q1 - q2) + abs(r1 - r2) == 1:
                    # Link matching sector and next sector on adjacent site
                    other_cells = site_to_cells[other_site]
                    neighbors.append(other_cells[cfg.sector])
                    neighbors.append(other_cells[(cfg.sector + 1) % 3])
            cfg.neighbor_ids = sorted(set(neighbors))

    def load_scenario(self, scenario_id: str) -> ScenarioSpec:
        if scenario_id not in SCENARIOS:
            raise ValueError(f"Unknown scenario_id: {scenario_id}")
        self._build_default_topology()
        spec = SCENARIOS[scenario_id]
        self.scenario_id = scenario_id
        self.time_of_day = spec.time_of_day

        if self.time_of_day == "night":
            for cid, cfg in self.cells.items():
                self._base_traffic[cid] = 14.0 if cfg.zone == "urban" else 7.2

        if scenario_id == "sleeping_cell":
            self._fault_state["CELL-04"]["sleeping_fault"] = True
            self._fault_state["CELL-05"]["traffic_multiplier"] = 1.38
            self._fault_state["CELL-06"]["traffic_multiplier"] = 1.32
            self._fault_state["CELL-01"]["traffic_multiplier"] = 1.25

        elif scenario_id == "stadium_prb_surge":
            for cid in ("CELL-01", "CELL-02", "CELL-03"):
                self._fault_state[cid]["traffic_multiplier"] = 2.15
            for cid in ("CELL-07", "CELL-08", "CELL-09"):
                self._fault_state[cid]["traffic_multiplier"] = 0.72

        elif scenario_id == "pci_collision":
            self.cells["CELL-14"].pci = 128
            self.cells["CELL-17"].pci = 128

        elif scenario_id == "backhaul_jitter":
            self._fault_state["CELL-19"]["backhaul_jitter_fault_ms"] = 44.0
            self._fault_state["CELL-20"]["backhaul_jitter_fault_ms"] = 42.0

        elif scenario_id == "antenna_mistilt":
            self.cells["CELL-06"].electrical_tilt_deg = 15.0
            self._fault_state["CELL-06"]["ret_drift_alarm"] = True

        elif scenario_id == "night_energy_saving":
            # Low night traffic already applied above; all suburban cells awake wasting power
            pass

        return spec

    def snapshot(self) -> Dict[str, Any]:
        return {
            "time_of_day": self.time_of_day,
            "scenario_id": self.scenario_id,
            "cells": copy.deepcopy(self.cells),
            "fault_state": copy.deepcopy(self._fault_state),
            "base_traffic": copy.deepcopy(self._base_traffic),
        }

    def restore(self, snap: Dict[str, Any]) -> None:
        self.time_of_day = snap["time_of_day"]
        self.scenario_id = snap["scenario_id"]
        self.cells = copy.deepcopy(snap["cells"])
        self._fault_state = copy.deepcopy(snap["fault_state"])
        self._base_traffic = copy.deepcopy(snap["base_traffic"])

    def apply_action(self, action: OptimizationAction) -> None:
        cfg = self.cells[action.cell_id]
        param = action.parameter
        if param == "radio_reset":
            if bool(action.proposed_value):
                self._fault_state[action.cell_id]["sleeping_fault"] = False
                # Clear spillover on immediate neighbors once sleeping cell recovers
                for nid in cfg.neighbor_ids:
                    if self._fault_state[nid]["traffic_multiplier"] > 1.0:
                        self._fault_state[nid]["traffic_multiplier"] = 1.0
            return
        if not hasattr(cfg, param):
            raise ValueError(f"Unsupported parameter: {param}")
        setattr(cfg, param, action.proposed_value)

    def apply_actions(self, actions: List[OptimizationAction]) -> None:
        for action in actions:
            self.apply_action(action)

    def _has_pci_collision(self, cid: str) -> bool:
        cfg = self.cells[cid]
        if cfg.carrier_sleep_enabled:
            return False
        for nid in cfg.neighbor_ids:
            ncfg = self.cells[nid]
            if not ncfg.carrier_sleep_enabled and ncfg.pci == cfg.pci:
                return True
        return False

    def _compute_effective_prb(self) -> Dict[str, float]:
        """Compute PRB load including CIO / tilt / power load-balancing and sleep transfer."""
        raw_prb: Dict[str, float] = {}
        for cid, cfg in self.cells.items():
            fs = self._fault_state[cid]
            if fs["sleeping_fault"]:
                raw_prb[cid] = 1.2
            else:
                raw_prb[cid] = self._base_traffic[cid] * fs["traffic_multiplier"]

        # Apply carrier sleep traffic transfer to awake intra-site anchor sector
        adjusted = dict(raw_prb)
        for cid, cfg in self.cells.items():
            if cfg.carrier_sleep_enabled:
                transferred = adjusted[cid]
                adjusted[cid] = 0.0
                awake_same_site = [
                    nid
                    for nid in cfg.neighbor_ids
                    if self.cells[nid].site_id == cfg.site_id and not self.cells[nid].carrier_sleep_enabled
                ]
                targets = awake_same_site or [
                    nid for nid in cfg.neighbor_ids if not self.cells[nid].carrier_sleep_enabled
                ]
                if targets:
                    share = transferred / len(targets)
                    for tid in targets:
                        adjusted[tid] += share

        # Apply RF load balancing (CIO offset + tilt delta + TX power delta) between awake neighbors
        final_prb = dict(adjusted)
        for cid, cfg in self.cells.items():
            if cfg.carrier_sleep_enabled or self._fault_state[cid]["sleeping_fault"]:
                continue
            awake_neighbors = [
                nid
                for nid in cfg.neighbor_ids
                if not self.cells[nid].carrier_sleep_enabled and not self._fault_state[nid]["sleeping_fault"]
            ]
            if not awake_neighbors:
                continue
            # Negative CIO or steeper tilt pushes traffic to neighbors
            optimal_tilt = 6.0 if cfg.zone == "urban" else 5.0
            push_score = (-cfg.cio_offset_db) * 0.055 + max(0.0, cfg.electrical_tilt_deg - optimal_tilt) * 0.032
            if push_score > 0.01:
                offload_frac = min(0.45, push_score)
                offload_load = adjusted[cid] * offload_frac
                # Prefer neighbors with positive CIO and lower load
                weights = []
                for nid in awake_neighbors:
                    ncfg = self.cells[nid]
                    w = max(0.1, 1.0 + ncfg.cio_offset_db * 0.35 + (ncfg.tx_power_dbm - 43.0) * 0.15)
                    weights.append((nid, w))
                total_w = sum(w for _, w in weights)
                final_prb[cid] -= offload_load
                for nid, w in weights:
                    final_prb[nid] += offload_load * (w / total_w)

        return {cid: round(max(0.0, min(99.5, val)), 2) for cid, val in final_prb.items()}

    def simulate(self, count_budget: bool = True) -> Tuple[List[CellKPI], List[Alarm]]:
        """Evaluate current RAN state and return cell KPIs and 3GPP alarms."""
        if count_budget:
            self.budget.consume_simulation(1)

        prb_map = self._compute_effective_prb()
        kpis: List[CellKPI] = []
        alarms: List[Alarm] = []
        alarm_idx = 1

        for cid in sorted(self.cells.keys()):
            cfg = self.cells[cid]
            fs = self._fault_state[cid]
            prb = prb_map[cid]
            optimal_tilt = 6.0 if cfg.zone == "urban" else 5.0
            base_power_dbm = 43.0 if cfg.zone == "urban" else 44.0

            if cfg.carrier_sleep_enabled:
                # Deep carrier sleep: minimal standby draw, traffic carried by anchor sector
                kpis.append(
                    CellKPI(
                        cell_id=cid,
                        zone=cfg.zone,
                        rsrp_dbm=-88.0,
                        sinr_db=14.5,
                        prb_utilization_pct=0.0,
                        dl_throughput_mbps=0.0,
                        ho_failure_rate_pct=0.4,
                        call_drop_rate_pct=0.2,
                        emergency_call_drop_rate_pct=0.02,
                        backhaul_jitter_ms=2.0,
                        power_watts=48.0,
                        active_ues=0,
                        sleeping=True,
                    )
                )
                continue

            # RSRP model
            base_rsrp = -85.0 if cfg.zone == "urban" else -89.0
            tilt_err = cfg.electrical_tilt_deg - optimal_tilt
            # Steep over-tilt causes severe coverage hole; moderate under-tilt slightly boosts edge
            tilt_rsrp_delta = -3.3 * max(0.0, tilt_err) + 0.6 * max(0.0, -tilt_err)
            power_delta = (cfg.tx_power_dbm - base_power_dbm) * 0.85
            rsrp = base_rsrp + tilt_rsrp_delta + power_delta

            # SINR model
            base_sinr = 16.5 if cfg.zone == "urban" else 14.8
            pci_conflict = self._has_pci_collision(cid)
            sinr = base_sinr - 1.35 * max(0.0, tilt_err) - 0.5 * max(0.0, -tilt_err)
            sinr -= max(0.0, (prb - 70.0) * 0.14)
            if pci_conflict:
                sinr -= 10.5

            # Backhaul jitter
            jitter = 2.4 + fs["backhaul_jitter_fault_ms"]
            # If traffic is mostly offloaded away from a jittery cell, user-experienced impact is damped
            offload_relief = 1.0
            if fs["backhaul_jitter_fault_ms"] > 10.0 and cfg.cio_offset_db <= -2.5:
                offload_relief = 0.28

            # Sleeping cell fault overrides radio behavior
            if fs["sleeping_fault"]:
                rsrp = -104.5
                sinr = -1.5
                dl_tp = 1.4
                ho_fail = 14.8
                call_drop = 4.6
                emerg_drop = 0.11
                active_ues = 1
                power_w = 295.0
                alarms.append(
                    Alarm(
                        alarm_id=f"ALM-{alarm_idx:03d}",
                        cell_id=cid,
                        code="3GPP-RAN-001",
                        severity="critical",
                        description="Zero-Traffic Silent Sleeping Cell detected (RSRP & UE collapse)",
                    )
                )
                alarm_idx += 1
            else:
                # Throughput model (Shannon-inspired scaled for 5G NR 100 MHz macro)
                spectral_eff = max(0.6, math.log2(1.0 + max(0.2, 10.0 ** (sinr / 10.0))))
                congestion_factor = 1.0 - 0.72 * max(0.0, (prb - 68.0) / 32.0)
                jitter_factor = 1.0 - min(0.55, (jitter - 2.4) * 0.011 * offload_relief)
                dl_tp = max(8.0, 22.0 * spectral_eff * congestion_factor * jitter_factor)

                # Handover failure rate
                ho_fail = 0.85
                if pci_conflict:
                    ho_fail += 16.4
                if fs["backhaul_jitter_fault_ms"] > 10.0:
                    hyst_bonus = 0.6 if cfg.handover_hysteresis_db >= 4.0 else 1.0
                    ho_fail += 11.2 * offload_relief * hyst_bonus
                if prb > 85.0:
                    ho_fail += (prb - 85.0) * 0.35
                if rsrp < -98.0:
                    ho_fail += (-98.0 - rsrp) * 0.45

                # Call drop rate
                call_drop = 0.35
                if prb > 85.0:
                    call_drop += (prb - 85.0) * 0.24
                if rsrp < -98.0:
                    call_drop += (-98.0 - rsrp) * 0.32
                if pci_conflict:
                    call_drop += 2.1
                if fs["backhaul_jitter_fault_ms"] > 10.0:
                    call_drop += 2.4 * offload_relief

                # Emergency call drop rate (strict operator SLA <= 0.15%)
                emerg_drop = 0.03 + max(0.0, (call_drop - 1.5) * 0.03)
                if rsrp < -105.0:
                    emerg_drop += 0.04

                # Active UEs
                active_ues = max(2, int(round(prb * (1.85 if cfg.zone == "urban" else 1.15))))

                # Power consumption (Watts): base static + load-dependent PA draw
                pa_scale = 10.0 ** ((cfg.tx_power_dbm - 43.0) / 10.0)
                power_w = 235.0 + 110.0 * pa_scale * (0.45 + 0.55 * (prb / 100.0))

                # 3GPP Alarms
                if prb >= 90.0:
                    alarms.append(
                        Alarm(
                            alarm_id=f"ALM-{alarm_idx:03d}",
                            cell_id=cid,
                            code="3GPP-RRM-019",
                            severity="major",
                            description=f"PRB Utilization Critical ({prb:.1f}% >= 90%)",
                        )
                    )
                    alarm_idx += 1
                if pci_conflict:
                    alarms.append(
                        Alarm(
                            alarm_id=f"ALM-{alarm_idx:03d}",
                            cell_id=cid,
                            code="3GPP-SON-014",
                            severity="critical",
                            description=f"PCI Collision/Confusion Detected (PCI={cfg.pci})",
                        )
                    )
                    alarm_idx += 1
                if fs["backhaul_jitter_fault_ms"] > 15.0:
                    alarms.append(
                        Alarm(
                            alarm_id=f"ALM-{alarm_idx:03d}",
                            cell_id=cid,
                            code="3GPP-TN-008",
                            severity="critical",
                            description=f"F1-U/Xn Backhaul Jitter Exceeded ({jitter:.1f} ms)",
                        )
                    )
                    alarm_idx += 1
                if fs["ret_drift_alarm"] and abs(cfg.electrical_tilt_deg - optimal_tilt) >= 3.0:
                    alarms.append(
                        Alarm(
                            alarm_id=f"ALM-{alarm_idx:03d}",
                            cell_id=cid,
                            code="3GPP-RET-003",
                            severity="major",
                            description=f"RET Actuator Electrical Tilt Drift ({cfg.electrical_tilt_deg:.1f} deg)",
                        )
                    )
                    alarm_idx += 1

            kpis.append(
                CellKPI(
                    cell_id=cid,
                    zone=cfg.zone,
                    rsrp_dbm=round(rsrp, 2),
                    sinr_db=round(sinr, 2),
                    prb_utilization_pct=round(prb, 2),
                    dl_throughput_mbps=round(dl_tp, 2),
                    ho_failure_rate_pct=round(ho_fail, 2),
                    call_drop_rate_pct=round(call_drop, 2),
                    emergency_call_drop_rate_pct=round(emerg_drop, 3),
                    backhaul_jitter_ms=round(jitter, 2),
                    power_watts=round(power_w, 1),
                    active_ues=active_ues,
                    sleeping=False,
                )
            )

        return kpis, alarms

    @staticmethod
    def summarize_kpis(kpis: List[CellKPI]) -> Dict[str, float]:
        awake = [k for k in kpis if not k.sleeping]
        if not awake:
            awake = kpis
        total_power_w = sum(k.power_watts for k in kpis)
        return {
            "mean_rsrp_dbm": round(sum(k.rsrp_dbm for k in awake) / len(awake), 2),
            "min_rsrp_dbm": round(min(k.rsrp_dbm for k in awake), 2),
            "mean_sinr_db": round(sum(k.sinr_db for k in awake) / len(awake), 2),
            "max_prb_pct": round(max(k.prb_utilization_pct for k in awake), 2),
            "mean_throughput_mbps": round(sum(k.dl_throughput_mbps for k in awake) / len(awake), 2),
            "max_ho_failure_pct": round(max(k.ho_failure_rate_pct for k in awake), 2),
            "max_call_drop_pct": round(max(k.call_drop_rate_pct for k in awake), 2),
            "max_emergency_drop_pct": round(max(k.emergency_call_drop_rate_pct for k in awake), 3),
            "total_power_watts": round(total_power_w, 1),
            "daily_energy_kwh": round(total_power_w * 24.0 / 1000.0, 2),
            "sleeping_cells": float(sum(1 for k in kpis if k.sleeping)),
        }

    @staticmethod
    def is_sla_healthy(kpis: List[CellKPI], time_of_day: str = "day") -> bool:
        awake = [k for k in kpis if not k.sleeping]
        for k in awake:
            if k.rsrp_dbm < -98.5:
                return False
            if k.sinr_db < 6.0:
                return False
            if k.prb_utilization_pct > 84.0:
                return False
            if k.ho_failure_rate_pct > 4.5:
                return False
            if k.call_drop_rate_pct > 1.8:
                return False
            if k.emergency_call_drop_rate_pct > 0.15:
                return False
        if time_of_day == "night":
            # In night energy scenario, SLA includes energy efficiency target (at least 6 suburban cells asleep)
            sleeping_count = sum(1 for k in kpis if k.sleeping)
            if sleeping_count < 6:
                return False
        return True
