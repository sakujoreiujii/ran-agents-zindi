"""Four specialized agents for closed-loop 5G/LTE RAN fault management and optimization.

1. TelemetryMonitorAgent: z-score + seasonal baseline + 3GPP alarm correlation.
2. RootCauseAgent: deterministic rule/graph-based 3GPP fault localization with confidence scoring.
3. OptimizationPlannerAgent: concrete RAN parameter action synthesis with predicted KPI/energy deltas.
4. SafetyGuardrailAgent: strict 3GPP/operator SLA bounds, rollback planning, and HITL escalation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

from .models import (
    Alarm,
    Anomaly,
    CellConfig,
    CellKPI,
    OptimizationAction,
    OptimizationPlan,
    RootCauseDiagnosis,
    SafetyDecision,
)
from .simulator import RANSimulator


# Seasonal (day/night x urban/suburban) KPI baselines: (mean, std)
SEASONAL_BASELINES: Dict[Tuple[str, str], Dict[str, Tuple[float, float]]] = {
    ("day", "urban"): {
        "rsrp_dbm": (-85.0, 2.5),
        "sinr_db": (16.5, 1.8),
        "prb_utilization_pct": (48.0, 10.0),
        "dl_throughput_mbps": (115.0, 14.0),
        "ho_failure_rate_pct": (0.85, 0.4),
        "call_drop_rate_pct": (0.35, 0.2),
        "backhaul_jitter_ms": (2.4, 0.6),
    },
    ("day", "suburban"): {
        "rsrp_dbm": (-89.0, 2.5),
        "sinr_db": (14.8, 1.8),
        "prb_utilization_pct": (34.0, 8.0),
        "dl_throughput_mbps": (105.0, 12.0),
        "ho_failure_rate_pct": (0.85, 0.4),
        "call_drop_rate_pct": (0.35, 0.2),
        "backhaul_jitter_ms": (2.4, 0.6),
    },
    ("night", "urban"): {
        "rsrp_dbm": (-85.0, 2.5),
        "sinr_db": (16.8, 1.8),
        "prb_utilization_pct": (14.0, 4.0),
        "dl_throughput_mbps": (122.0, 12.0),
        "ho_failure_rate_pct": (0.8, 0.35),
        "call_drop_rate_pct": (0.3, 0.15),
        "backhaul_jitter_ms": (2.4, 0.5),
    },
    ("night", "suburban"): {
        "rsrp_dbm": (-89.0, 2.5),
        "sinr_db": (15.0, 1.8),
        "prb_utilization_pct": (7.5, 2.5),
        "dl_throughput_mbps": (110.0, 10.0),
        "ho_failure_rate_pct": (0.8, 0.35),
        "call_drop_rate_pct": (0.3, 0.15),
        "backhaul_jitter_ms": (2.4, 0.5),
    },
}


class TelemetryMonitorAgent:
    """Detects 5G/LTE cell KPI anomalies using z-score + seasonal baseline + 3GPP alarms."""

    def __init__(self, z_threshold: float = 2.8) -> None:
        self.z_threshold = z_threshold

    def detect(
        self,
        kpis: List[CellKPI],
        alarms: List[Alarm],
        cells: Dict[str, CellConfig],
        time_of_day: str = "day",
    ) -> List[Anomaly]:
        anomalies: List[Anomaly] = []
        alarms_by_cell: Dict[str, List[Alarm]] = {}
        for alm in alarms:
            alarms_by_cell.setdefault(alm.cell_id, []).append(alm)

        for kpi in kpis:
            if kpi.sleeping:
                continue
            baseline = SEASONAL_BASELINES[(time_of_day, kpi.zone)]
            cell_alarms = alarms_by_cell.get(kpi.cell_id, [])
            alarm_codes = [a.code for a in cell_alarms]

            # 1. Sleeping cell detection (silent RSRP & UE collapse)
            rsrp_mean, rsrp_std = baseline["rsrp_dbm"]
            rsrp_z = (kpi.rsrp_dbm - rsrp_mean) / rsrp_std
            if (kpi.active_ues <= 2 and kpi.dl_throughput_mbps < 5.0 and rsrp_z < -4.0) or (
                "3GPP-RAN-001" in alarm_codes
            ):
                anomalies.append(
                    Anomaly(
                        cell_id=kpi.cell_id,
                        anomaly_type="sleeping_cell",
                        severity="critical",
                        z_score=round(abs(rsrp_z), 2),
                        metric="rsrp_dbm",
                        observed_value=kpi.rsrp_dbm,
                        baseline_value=rsrp_mean,
                        correlated_alarms=alarm_codes,
                    )
                )
                continue

            # 2. PCI conflict detection (SINR collapse + HO failure spike + SON alarm)
            sinr_mean, sinr_std = baseline["sinr_db"]
            sinr_z = (kpi.sinr_db - sinr_mean) / sinr_std
            if "3GPP-SON-014" in alarm_codes or (sinr_z < -4.0 and kpi.ho_failure_rate_pct > 12.0):
                anomalies.append(
                    Anomaly(
                        cell_id=kpi.cell_id,
                        anomaly_type="pci_conflict",
                        severity="critical",
                        z_score=round(abs(sinr_z), 2),
                        metric="sinr_db",
                        observed_value=kpi.sinr_db,
                        baseline_value=sinr_mean,
                        correlated_alarms=alarm_codes,
                    )
                )

            # 3. Backhaul jitter detection (TN alarm or high F1-U/Xn jitter)
            jit_mean, jit_std = baseline["backhaul_jitter_ms"]
            jit_z = (kpi.backhaul_jitter_ms - jit_mean) / jit_std
            if ("3GPP-TN-008" in alarm_codes or jit_z > 8.0) and kpi.ho_failure_rate_pct > 4.5:
                anomalies.append(
                    Anomaly(
                        cell_id=kpi.cell_id,
                        anomaly_type="backhaul_jitter",
                        severity="critical",
                        z_score=round(abs(jit_z), 2),
                        metric="backhaul_jitter_ms",
                        observed_value=kpi.backhaul_jitter_ms,
                        baseline_value=jit_mean,
                        correlated_alarms=alarm_codes,
                    )
                )

            # 4. PRB congestion detection
            prb_mean, prb_std = baseline["prb_utilization_pct"]
            prb_z = (kpi.prb_utilization_pct - prb_mean) / prb_std
            if kpi.prb_utilization_pct > 84.0 or (prb_z >= self.z_threshold and kpi.prb_utilization_pct > 80.0):
                anomalies.append(
                    Anomaly(
                        cell_id=kpi.cell_id,
                        anomaly_type="prb_congestion",
                        severity="major",
                        z_score=round(abs(prb_z), 2),
                        metric="prb_utilization_pct",
                        observed_value=kpi.prb_utilization_pct,
                        baseline_value=prb_mean,
                        correlated_alarms=alarm_codes,
                    )
                )

            # 5. Coverage hole / Antenna electrical mis-tilt
            if (
                "3GPP-RET-003" in alarm_codes
                or (rsrp_z <= -3.5 and kpi.call_drop_rate_pct > 1.8 and kpi.active_ues > 2)
            ):
                anomalies.append(
                    Anomaly(
                        cell_id=kpi.cell_id,
                        anomaly_type="coverage_hole_mistilt",
                        severity="major",
                        z_score=round(abs(rsrp_z), 2),
                        metric="rsrp_dbm",
                        observed_value=kpi.rsrp_dbm,
                        baseline_value=rsrp_mean,
                        correlated_alarms=alarm_codes,
                    )
                )

            # 6. Night-time energy waste on low-traffic secondary suburban sectors
            cfg = cells[kpi.cell_id]
            if (
                time_of_day == "night"
                and kpi.zone == "suburban"
                and cfg.sector in (1, 2)
                and kpi.prb_utilization_pct < 12.0
                and kpi.active_ues <= 12
                and kpi.power_watts > 260.0
            ):
                anomalies.append(
                    Anomaly(
                        cell_id=kpi.cell_id,
                        anomaly_type="energy_waste_night",
                        severity="minor",
                        z_score=3.1,
                        metric="power_watts",
                        observed_value=kpi.power_watts,
                        baseline_value=48.0,
                        correlated_alarms=alarm_codes,
                    )
                )

        return anomalies


class RootCauseAgent:
    """Deterministic + rule/graph-based 3GPP fault localization with confidence scoring."""

    FAULT_PRIORITY = [
        "sleeping_cell",
        "pci_conflict",
        "backhaul_jitter",
        "coverage_hole_mistilt",
        "prb_congestion",
        "energy_waste_night",
    ]

    THREE_GPP_REFS = {
        "sleeping_cell": "3GPP TS 32.541 (Self-Healing / Sleeping Cell Detection)",
        "pci_conflict": "3GPP TS 36.300 / TS 38.300 (SON PCI Collision & Confusion)",
        "backhaul_jitter": "3GPP TS 38.470 / TS 38.420 (F1-U & Xn-U Transport SLA)",
        "coverage_hole_mistilt": "3GPP TS 28.552 / TS 32.522 (CCO & RET Electrical Tilt)",
        "prb_congestion": "3GPP TS 38.300 / TS 28.313 (MLB Mobility Load Balancing)",
        "energy_waste_night": "3GPP TS 28.310 (Energy Saving Management / Carrier Sleep)",
    }

    def diagnose(
        self,
        anomalies: List[Anomaly],
        kpis: List[CellKPI],
        alarms: List[Alarm],
        cells: Dict[str, CellConfig],
    ) -> Optional[RootCauseDiagnosis]:
        if not anomalies:
            return None

        by_type: Dict[str, List[Anomaly]] = {}
        for an in anomalies:
            by_type.setdefault(an.anomaly_type, []).append(an)

        # Pick highest-priority active fault class
        chosen_type = next((ft for ft in self.FAULT_PRIORITY if ft in by_type), anomalies[0].anomaly_type)
        group = by_type[chosen_type]
        primary_cells = sorted({a.cell_id for a in group})

        # Topology graph correlation: find impacted neighbors
        impacted_set: Set[str] = set()
        for cid in primary_cells:
            for nid in cells[cid].neighbor_ids:
                if nid not in primary_cells:
                    impacted_set.add(nid)

        kpi_map = {k.cell_id: k for k in kpis}
        evidence: List[str] = []
        confidence = 0.82

        for an in group[:4]:
            evidence.append(
                f"{an.cell_id}: {an.metric}={an.observed_value} vs baseline {an.baseline_value} (z={an.z_score})"
            )
            if an.correlated_alarms:
                evidence.append(f"{an.cell_id}: correlated 3GPP alarms={','.join(an.correlated_alarms)}")
                confidence = min(0.99, confidence + 0.06)

        if chosen_type == "pci_conflict":
            # Verify shared PCI on neighbor graph edge
            for cid in primary_cells:
                pci = cells[cid].pci
                colliders = [nid for nid in cells[cid].neighbor_ids if cells[nid].pci == pci]
                if colliders:
                    evidence.append(f"Graph edge confirmed: {cid} and {colliders} share PCI={pci}")
                    confidence = min(0.99, confidence + 0.08)
        elif chosen_type == "sleeping_cell":
            # Check neighbor PRB spillover
            spillover = [nid for nid in impacted_set if kpi_map[nid].prb_utilization_pct > 55.0]
            if spillover:
                evidence.append(f"Neighbor PRB spillover observed on {sorted(spillover)}")
                confidence = min(0.99, confidence + 0.07)
        elif chosen_type == "coverage_hole_mistilt":
            for cid in primary_cells:
                evidence.append(
                    f"{cid}: electrical_tilt_deg={cells[cid].electrical_tilt_deg} deg exceeds optimal baseline"
                )
                confidence = min(0.98, confidence + 0.07)
        elif chosen_type == "backhaul_jitter":
            evidence.append("Transport-layer F1-U/Xn jitter fault isolated; RF offload required while transport escalates")
            confidence = min(0.98, confidence + 0.06)
        elif chosen_type == "prb_congestion":
            spare = [nid for nid in impacted_set if kpi_map[nid].prb_utilization_pct < 55.0]
            evidence.append(f"Adjacent capacity available on {len(spare)} neighbor cells for Mobility Load Balancing")
            confidence = min(0.97, confidence + 0.06)
        elif chosen_type == "energy_waste_night":
            evidence.append(f"{len(primary_cells)} suburban secondary sectors <12% PRB during night window")
            confidence = 0.96

        return RootCauseDiagnosis(
            fault_type=chosen_type,
            primary_cells=primary_cells,
            impacted_neighbors=sorted(impacted_set),
            confidence=round(confidence, 2),
            evidence=evidence,
            three_gpp_ref=self.THREE_GPP_REFS[chosen_type],
            summary=f"Localized {chosen_type} on {', '.join(primary_cells)} (confidence {confidence:.2f})",
        )


class OptimizationPlannerAgent:
    """Proposes concrete RAN parameter actions with predicted KPI and energy deltas."""

    def plan(
        self,
        diagnosis: RootCauseDiagnosis,
        kpis: List[CellKPI],
        cells: Dict[str, CellConfig],
    ) -> OptimizationPlan:
        kpi_map = {k.cell_id: k for k in kpis}
        actions: List[OptimizationAction] = []
        ft = diagnosis.fault_type
        pred_tp_gain = 0.0
        pred_energy_kwh = 0.0
        blast_radius = "low"
        notes = ""

        if ft == "sleeping_cell":
            for cid in diagnosis.primary_cells:
                actions.append(
                    OptimizationAction(
                        cell_id=cid,
                        parameter="radio_reset",
                        current_value=False,
                        proposed_value=True,
                        rationale="Trigger 3GPP self-healing radio unit warm reset on silent cell",
                    )
                )
            pred_tp_gain = 14.0
            blast_radius = "low"
            notes = "Restores silent cell RF carrier and relieves neighbor PRB spillover."

        elif ft == "prb_congestion":
            for cid in diagnosis.primary_cells:
                cfg = cells[cid]
                actions.append(
                    OptimizationAction(
                        cell_id=cid,
                        parameter="cio_offset_db",
                        current_value=cfg.cio_offset_db,
                        proposed_value=-3.0,
                        rationale="Shift cell individual offset to offload edge UEs to underloaded neighbors",
                    )
                )
                actions.append(
                    OptimizationAction(
                        cell_id=cid,
                        parameter="electrical_tilt_deg",
                        current_value=cfg.electrical_tilt_deg,
                        proposed_value=round(min(12.0, cfg.electrical_tilt_deg + 2.0), 1),
                        rationale="Increase down-tilt by 2 deg to shrink congested cell footprint",
                    )
                )
                actions.append(
                    OptimizationAction(
                        cell_id=cid,
                        parameter="handover_hysteresis_db",
                        current_value=cfg.handover_hysteresis_db,
                        proposed_value=2.0,
                        rationale="Lower HO hysteresis slightly to accelerate load-balancing handovers",
                    )
                )
            # Boost spare-capacity neighbors (top 3 least-loaded neighbors)
            spare_neighbors = sorted(
                [nid for nid in diagnosis.impacted_neighbors if kpi_map[nid].prb_utilization_pct < 60.0],
                key=lambda x: kpi_map[x].prb_utilization_pct,
            )[:3]
            for nid in spare_neighbors:
                ncfg = cells[nid]
                actions.append(
                    OptimizationAction(
                        cell_id=nid,
                        parameter="cio_offset_db",
                        current_value=ncfg.cio_offset_db,
                        proposed_value=3.0,
                        rationale="Attract offloaded UEs from congested stadium cluster",
                    )
                )
                actions.append(
                    OptimizationAction(
                        cell_id=nid,
                        parameter="tx_power_dbm",
                        current_value=ncfg.tx_power_dbm,
                        proposed_value=round(min(46.0, ncfg.tx_power_dbm + 1.5), 1),
                        rationale="Extend neighbor coverage slightly to absorb stadium edge users",
                    )
                )
            pred_tp_gain = 18.5
            blast_radius = "medium"
            notes = "Closed-loop Mobility Load Balancing (MLB) across congested cluster and 3 spare neighbors."

        elif ft == "pci_conflict":
            used_pcis = {c.pci for c in cells.values()}
            # Reassign second cell in each colliding pair to a clean PCI
            reassigned: Set[str] = set()
            for cid in diagnosis.primary_cells:
                cfg = cells[cid]
                colliders = [nid for nid in cfg.neighbor_ids if cells[nid].pci == cfg.pci and nid not in reassigned]
                if colliders and cid not in reassigned:
                    target = sorted(colliders)[-1]
                    new_pci = 300
                    while new_pci in used_pcis:
                        new_pci += 3
                    used_pcis.add(new_pci)
                    reassigned.add(target)
                    actions.append(
                        OptimizationAction(
                            cell_id=target,
                            parameter="pci",
                            current_value=cells[target].pci,
                            proposed_value=new_pci,
                            rationale=f"Assign conflict-free PCI={new_pci} to eliminate collision with {cid}",
                        )
                    )
            pred_tp_gain = 11.0
            blast_radius = "low"
            notes = "Graph-colored SON PCI reassignment with zero neighbor or 2-hop conflict."

        elif ft == "backhaul_jitter":
            for cid in diagnosis.primary_cells:
                cfg = cells[cid]
                actions.append(
                    OptimizationAction(
                        cell_id=cid,
                        parameter="cio_offset_db",
                        current_value=cfg.cio_offset_db,
                        proposed_value=-3.5,
                        rationale="Offload user traffic away from jitter-degraded backhaul sector",
                    )
                )
                actions.append(
                    OptimizationAction(
                        cell_id=cid,
                        parameter="electrical_tilt_deg",
                        current_value=cfg.electrical_tilt_deg,
                        proposed_value=round(min(12.0, cfg.electrical_tilt_deg + 2.0), 1),
                        rationale="Shrink affected cell footprint during transport degradation",
                    )
                )
                actions.append(
                    OptimizationAction(
                        cell_id=cid,
                        parameter="handover_hysteresis_db",
                        current_value=cfg.handover_hysteresis_db,
                        proposed_value=4.5,
                        rationale="Increase HO hysteresis to prevent ping-pong handovers under jitter",
                    )
                )
                actions.append(
                    OptimizationAction(
                        cell_id=cid,
                        parameter="handover_ttt_ms",
                        current_value=cfg.handover_ttt_ms,
                        proposed_value=240,
                        rationale="Extend Time-to-Trigger to stabilize mobility during transport fault",
                    )
                )
            healthy_neighbors = sorted(
                [nid for nid in diagnosis.impacted_neighbors if kpi_map[nid].backhaul_jitter_ms < 10.0],
                key=lambda x: kpi_map[x].prb_utilization_pct,
            )[:2]
            for nid in healthy_neighbors:
                ncfg = cells[nid]
                actions.append(
                    OptimizationAction(
                        cell_id=nid,
                        parameter="cio_offset_db",
                        current_value=ncfg.cio_offset_db,
                        proposed_value=3.0,
                        rationale="Absorb traffic offloaded from jitter-impacted transport ring",
                    )
                )
                actions.append(
                    OptimizationAction(
                        cell_id=nid,
                        parameter="tx_power_dbm",
                        current_value=ncfg.tx_power_dbm,
                        proposed_value=round(min(46.0, ncfg.tx_power_dbm + 1.5), 1),
                        rationale="Compensate edge coverage for offloaded UEs",
                    )
                )
            pred_tp_gain = 7.5
            blast_radius = "high"
            notes = "RF traffic offload mitigates user impact while flagging transport hardware escalation."

        elif ft == "coverage_hole_mistilt":
            for cid in diagnosis.primary_cells:
                cfg = cells[cid]
                target_tilt = 6.0 if cfg.zone == "urban" else 5.0
                # Step toward target respecting max 4 deg per step guardrail
                delta = target_tilt - cfg.electrical_tilt_deg
                step_delta = max(-4.0, min(4.0, delta))
                new_tilt = round(cfg.electrical_tilt_deg + step_delta, 1)
                actions.append(
                    OptimizationAction(
                        cell_id=cid,
                        parameter="electrical_tilt_deg",
                        current_value=cfg.electrical_tilt_deg,
                        proposed_value=new_tilt,
                        rationale=f"Correct RET electrical tilt drift toward {target_tilt} deg (bounded <=4 deg/step)",
                    )
                )
            pred_tp_gain = 8.0
            blast_radius = "low"
            notes = "Incremental RET electrical tilt recovery within per-step safety limit."

        elif ft == "energy_waste_night":
            # Batch up to 4 cells per step to stay well within safe blast-radius per closed-loop step
            batch = diagnosis.primary_cells[:4]
            anchor_sites_boosted: Set[str] = set()
            for cid in batch:
                cfg = cells[cid]
                actions.append(
                    OptimizationAction(
                        cell_id=cid,
                        parameter="carrier_sleep_enabled",
                        current_value=cfg.carrier_sleep_enabled,
                        proposed_value=True,
                        rationale="Enable 3GPP deep carrier sleep during low-traffic night window (<12% PRB)",
                    )
                )
                # Ensure site anchor sector 0 compensates coverage
                if cfg.site_id not in anchor_sites_boosted:
                    anchor = next(
                        (c for c in cells.values() if c.site_id == cfg.site_id and c.sector == 0),
                        None,
                    )
                    if anchor and anchor.tx_power_dbm < 45.0:
                        actions.append(
                            OptimizationAction(
                                cell_id=anchor.cell_id,
                                parameter="tx_power_dbm",
                                current_value=anchor.tx_power_dbm,
                                proposed_value=round(min(45.5, anchor.tx_power_dbm + 1.0), 1),
                                rationale="Slightly boost anchor sector TX power to preserve night coverage",
                            )
                        )
                        anchor_sites_boosted.add(cfg.site_id)
            pred_tp_gain = 0.0
            pred_energy_kwh = round(len(batch) * 0.25 * 24.0, 2)
            blast_radius = "medium"
            notes = f"Batched carrier sleep on {len(batch)} low-traffic suburban sectors with anchor coverage compensation."

        return OptimizationPlan(
            fault_type=ft,
            actions=actions,
            predicted_throughput_gain_pct=pred_tp_gain,
            predicted_energy_savings_kwh_day=pred_energy_kwh,
            blast_radius=blast_radius,
            notes=notes,
        )


class SafetyGuardrailAgent:
    """Enforces strict 3GPP/operator SLA bounds, rollback plans, and HITL escalation."""

    MAX_TILT_DELTA_PER_STEP = 4.0
    MAX_TX_POWER_DELTA_PER_STEP = 4.0
    MIN_TILT_DEG = 0.0
    MAX_TILT_DEG = 15.0
    MIN_TX_POWER_DBM = 30.0
    MAX_TX_POWER_DBM = 46.0
    MAX_EMERGENCY_DROP_PCT = 0.15
    MAX_EMERGENCY_DROP_INCREASE_PCT = 0.02
    MAX_SLEEP_PRB_PCT = 18.0
    MAX_SLEEP_UES = 15
    HIGH_BLAST_CELL_COUNT = 6

    def evaluate(
        self,
        plan: OptimizationPlan,
        kpis: List[CellKPI],
        cells: Dict[str, CellConfig],
        simulator: Optional[RANSimulator] = None,
    ) -> SafetyDecision:
        kpi_map = {k.cell_id: k for k in kpis}
        approved_actions: List[OptimizationAction] = []
        rejected_actions: List[Dict[str, Any]] = []
        rollback_plan: List[OptimizationAction] = []
        checks: List[str] = []
        violations_prevented = 0

        for act in plan.actions:
            cfg = cells[act.cell_id]
            kpi = kpi_map[act.cell_id]
            reason: Optional[str] = None

            if act.parameter == "electrical_tilt_deg":
                new_val = float(act.proposed_value)
                delta = abs(new_val - cfg.electrical_tilt_deg)
                if not (self.MIN_TILT_DEG <= new_val <= self.MAX_TILT_DEG):
                    reason = f"Tilt {new_val} deg outside allowed [{self.MIN_TILT_DEG}, {self.MAX_TILT_DEG}]"
                elif delta > self.MAX_TILT_DELTA_PER_STEP + 1e-6:
                    reason = f"Tilt delta {delta:.1f} deg exceeds max {self.MAX_TILT_DELTA_PER_STEP} deg/step"

            elif act.parameter == "tx_power_dbm":
                new_val = float(act.proposed_value)
                delta = abs(new_val - cfg.tx_power_dbm)
                if not (self.MIN_TX_POWER_DBM <= new_val <= self.MAX_TX_POWER_DBM):
                    reason = f"TX power {new_val} dBm outside allowed [{self.MIN_TX_POWER_DBM}, {self.MAX_TX_POWER_DBM}]"
                elif delta > self.MAX_TX_POWER_DELTA_PER_STEP + 1e-6:
                    reason = f"TX power delta {delta:.1f} dBm exceeds max {self.MAX_TX_POWER_DELTA_PER_STEP} dBm/step"

            elif act.parameter == "carrier_sleep_enabled" and bool(act.proposed_value):
                if kpi.prb_utilization_pct > self.MAX_SLEEP_PRB_PCT:
                    reason = f"Refused carrier sleep: cell PRB {kpi.prb_utilization_pct}% > {self.MAX_SLEEP_PRB_PCT}%"
                elif kpi.active_ues > self.MAX_SLEEP_UES:
                    reason = f"Refused carrier sleep: active UEs {kpi.active_ues} > {self.MAX_SLEEP_UES}"
                elif kpi.emergency_call_drop_rate_pct > 0.08:
                    reason = "Refused carrier sleep: elevated emergency call drop risk"
                else:
                    # Ensure at least one intra-site anchor cell remains awake
                    awake_siblings = [
                        c.cell_id
                        for c in cells.values()
                        if c.site_id == cfg.site_id and c.cell_id != cfg.cell_id and not c.carrier_sleep_enabled
                    ]
                    if not awake_siblings:
                        reason = "Refused carrier sleep: would leave site with zero awake anchor sectors"

            elif act.parameter == "pci":
                new_pci = int(act.proposed_value)
                if not (0 <= new_pci <= 1007):
                    reason = f"PCI {new_pci} outside 3GPP NR range [0, 1007]"
                else:
                    neighbor_pcis = {cells[nid].pci for nid in cfg.neighbor_ids}
                    if new_pci in neighbor_pcis:
                        reason = f"Proposed PCI {new_pci} collides with immediate neighbor"

            if reason:
                rejected_actions.append({"action": act.to_dict(), "reason": reason})
                violations_prevented += 1
            else:
                approved_actions.append(act)
                if act.parameter != "radio_reset":
                    rollback_plan.append(
                        OptimizationAction(
                            cell_id=act.cell_id,
                            parameter=act.parameter,
                            current_value=act.proposed_value,
                            proposed_value=act.current_value,
                            rationale=f"Rollback {act.parameter} on {act.cell_id} to {act.current_value}",
                        )
                    )

        checks.append(
            f"Parameter bounds check: {len(approved_actions)} approved, {len(rejected_actions)} rejected"
        )

        # Pre-apply dry-run emergency call drop SLA check if simulator provided and budget allows
        baseline_max_emerg = max(k.emergency_call_drop_rate_pct for k in kpis if not k.sleeping)
        if simulator is not None and approved_actions and simulator.budget.remaining >= 2:
            snap = simulator.snapshot()
            try:
                simulator.apply_actions(approved_actions)
                preview_kpis, _ = simulator.simulate(count_budget=True)
                preview_awake = [k for k in preview_kpis if not k.sleeping]
                preview_max_emerg = max(k.emergency_call_drop_rate_pct for k in preview_awake)
                if (
                    preview_max_emerg > self.MAX_EMERGENCY_DROP_PCT
                    or preview_max_emerg > baseline_max_emerg + self.MAX_EMERGENCY_DROP_INCREASE_PCT
                ):
                    violations_prevented += 1
                    checks.append(
                        f"Dry-run SLA REJECTED: emergency call drop {preview_max_emerg:.3f}% vs limit {self.MAX_EMERGENCY_DROP_PCT:.2f}%"
                    )
                    rejected_actions.append(
                        {
                            "action": "entire_plan",
                            "reason": f"Emergency call drop SLA breach ({preview_max_emerg:.3f}%)",
                        }
                    )
                    approved_actions = []
                    rollback_plan = []
                else:
                    checks.append(
                        f"Dry-run emergency SLA verified: max eCall drop {preview_max_emerg:.3f}% <= {self.MAX_EMERGENCY_DROP_PCT:.2f}%"
                    )
            finally:
                simulator.restore(snap)

        # Human-in-the-loop escalation check for high-blast-radius or transport hardware faults
        affected_cells = {a.cell_id for a in approved_actions}
        requires_escalation = False
        escalation_reason: Optional[str] = None
        if plan.blast_radius == "high" or len(affected_cells) > self.HIGH_BLAST_CELL_COUNT:
            requires_escalation = True
            escalation_reason = (
                f"High blast radius ({plan.blast_radius}, {len(affected_cells)} cells) or transport hardware fault: "
                "local RF mitigation approved within SLA; NOC human review ticket opened."
            )
            checks.append("HITL escalation ticket flagged for NOC engineer review")
        else:
            checks.append("Blast radius within autonomous execution threshold")

        return SafetyDecision(
            approved=len(approved_actions) > 0,
            approved_actions=approved_actions,
            rejected_actions=rejected_actions,
            rollback_plan=rollback_plan,
            requires_human_escalation=requires_escalation,
            escalation_reason=escalation_reason,
            safety_checks=checks,
            violations_prevented=violations_prevented,
        )
