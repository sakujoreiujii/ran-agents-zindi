#!/usr/bin/env python3
"""Benchmark runner comparing Baseline (no-agent) vs Multi-Agent Closed-Loop RAN across 6 scenarios.

Outputs:
  - results/benchmark_report.json
  - results/benchmark_report.md
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from ran_agents.orchestrator import Orchestrator
from ran_agents.simulator import RANSimulator, SCENARIOS


def compute_f1(predicted: set[str], ground_truth: set[str]) -> Dict[str, float]:
    tp = len(predicted & ground_truth)
    fp = len(predicted - ground_truth)
    fn = len(ground_truth - predicted)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def run_benchmark(output_dir: str = "results") -> Dict[str, Any]:
    orchestrator = Orchestrator(max_steps=4, max_simulations=12)
    scenario_results: List[Dict[str, Any]] = []

    total_tp = 0
    total_fp = 0
    total_fn = 0
    rc_correct = 0
    recovery_times: List[float] = []
    recovery_steps: List[int] = []
    tp_gains: List[float] = []
    affected_tp_gains: List[float] = []
    total_safety_violations = 0
    total_sims_used = 0
    total_sim_budget = 0
    night_energy_saved_pct = 0.0
    night_energy_saved_kwh = 0.0

    for scenario_id, spec in SCENARIOS.items():
        # Baseline (no-agent) evaluation
        base_sim = RANSimulator(scenario_id=scenario_id)
        base_kpis, _ = base_sim.simulate(count_budget=False)
        base_sla_ok = base_sim.is_sla_healthy(base_kpis, time_of_day=base_sim.time_of_day)
        base_kpi_map = {k.cell_id: k for k in base_kpis}

        # Multi-agent closed-loop episode
        trace = orchestrator.run_episode(scenario_id)
        # Reconstruct final affected-cell throughput via replay on a clean simulator
        replay_sim = RANSimulator(scenario_id=scenario_id)
        for s in trace.step_logs:
            if s.get("applied") and s.get("safety"):
                for act_d in s["safety"]["approved_actions"]:
                    from ran_agents.models import OptimizationAction
                    replay_sim.apply_action(OptimizationAction(**act_d))
        final_kpis, _ = replay_sim.simulate(count_budget=False)
        final_kpi_map = {k.cell_id: k for k in final_kpis}
        aff_base_tp = sum(base_kpi_map[c].dl_throughput_mbps for c in spec.ground_truth_cells) / len(spec.ground_truth_cells)
        aff_final_tp = sum(final_kpi_map[c].dl_throughput_mbps for c in spec.ground_truth_cells) / len(spec.ground_truth_cells)
        aff_tp_gain_pct = round(((aff_final_tp - aff_base_tp) / aff_base_tp) * 100.0, 2) if aff_base_tp > 0 else 0.0

        # Step 1 detection & root-cause accuracy against ground truth
        first_step = trace.step_logs[0] if trace.step_logs else {}
        detected_cells = {
            an["cell_id"]
            for an in first_step.get("anomalies", [])
            if an["anomaly_type"] == spec.ground_truth_fault
        }
        gt_cells = set(spec.ground_truth_cells)
        cell_f1 = compute_f1(detected_cells, gt_cells)
        total_tp += int(cell_f1["tp"])
        total_fp += int(cell_f1["fp"])
        total_fn += int(cell_f1["fn"])

        diag = first_step.get("diagnosis") or {}
        predicted_fault = diag.get("fault_type", "none")
        rc_match = predicted_fault == spec.ground_truth_fault
        if rc_match:
            rc_correct += 1

        base_tp = trace.baseline_summary["mean_throughput_mbps"]
        final_tp = trace.final_summary["mean_throughput_mbps"]
        tp_gain_pct = round(((final_tp - base_tp) / base_tp) * 100.0, 2) if base_tp > 0 else 0.0

        base_pwr = trace.baseline_summary["total_power_watts"]
        final_pwr = trace.final_summary["total_power_watts"]
        energy_saved_pct = round(((base_pwr - final_pwr) / base_pwr) * 100.0, 2) if base_pwr > 0 else 0.0
        energy_saved_kwh = round((base_pwr - final_pwr) * 24.0 / 1000.0, 2)

        if scenario_id == "night_energy_saving":
            night_energy_saved_pct = energy_saved_pct
            night_energy_saved_kwh = energy_saved_kwh
        else:
            tp_gains.append(tp_gain_pct)
            affected_tp_gains.append(aff_tp_gain_pct)

        if trace.sla_recovered:
            recovery_times.append(trace.recovery_time_seconds)
            recovery_steps.append(trace.steps_taken)

        total_safety_violations += trace.safety_violations
        total_sims_used += trace.budget.used_simulations
        total_sim_budget += trace.budget.max_simulations

        scenario_results.append(
            {
                "scenario_id": scenario_id,
                "title": spec.title,
                "ground_truth_fault": spec.ground_truth_fault,
                "predicted_fault": predicted_fault,
                "root_cause_correct": rc_match,
                "detection_f1": cell_f1["f1"],
                "baseline_sla_healthy": base_sla_ok,
                "agent_sla_recovered": trace.sla_recovered,
                "steps_to_recover": trace.steps_taken,
                "recovery_time_seconds": trace.recovery_time_seconds,
                "baseline_throughput_mbps": base_tp,
                "final_throughput_mbps": final_tp,
                "throughput_gain_pct": tp_gain_pct,
                "affected_cells_throughput_gain_pct": aff_tp_gain_pct,
                "baseline_power_watts": base_pwr,
                "final_power_watts": final_pwr,
                "energy_saved_pct": energy_saved_pct,
                "energy_saved_kwh_day": energy_saved_kwh,
                "max_emergency_drop_pct": trace.final_summary["max_emergency_drop_pct"],
                "safety_violations": trace.safety_violations,
                "simulations_used": trace.budget.used_simulations,
                "simulations_budget": trace.budget.max_simulations,
                "human_escalation_flagged": any(
                    (s.get("safety") or {}).get("requires_human_escalation", False)
                    for s in trace.step_logs
                ),
            }
        )

    micro_prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    micro_rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    micro_f1 = (2 * micro_prec * micro_rec / (micro_prec + micro_rec)) if (micro_prec + micro_rec) else 0.0

    aggregate = {
        "scenarios_total": len(SCENARIOS),
        "baseline_sla_healthy_count": sum(1 for r in scenario_results if r["baseline_sla_healthy"]),
        "agent_sla_recovered_count": sum(1 for r in scenario_results if r["agent_sla_recovered"]),
        "fault_detection_f1": round(micro_f1, 4),
        "root_cause_accuracy": round(rc_correct / len(SCENARIOS), 4),
        "mean_sla_recovery_steps": round(sum(recovery_steps) / len(recovery_steps), 2) if recovery_steps else -1.0,
        "mean_sla_recovery_seconds": round(sum(recovery_times) / len(recovery_times), 1) if recovery_times else -1.0,
        "mean_throughput_gain_pct_fault_scenarios": round(sum(tp_gains) / len(tp_gains), 2) if tp_gains else 0.0,
        "mean_affected_cells_throughput_gain_pct": round(sum(affected_tp_gains) / len(affected_tp_gains), 2) if affected_tp_gains else 0.0,
        "mean_throughput_gain_pct_all": round(
            sum(r["throughput_gain_pct"] for r in scenario_results) / len(scenario_results), 2
        ),
        "night_energy_saved_pct": night_energy_saved_pct,
        "night_energy_saved_kwh_day": night_energy_saved_kwh,
        "safety_violations": total_safety_violations,
        "total_simulations_used": total_sims_used,
        "total_simulations_budget": total_sim_budget,
        "simulation_budget_utilization_pct": round((total_sims_used / total_sim_budget) * 100.0, 1),
    }

    report = {
        "challenge": "Zindi ITU AI Agents for RAN Challenge",
        "aggregate": aggregate,
        "scenarios": scenario_results,
    }

    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, "benchmark_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    md_lines = [
        "# Benchmark Report: Multi-Agent Closed-Loop 5G RAN",
        "",
        "## Aggregate Metrics (Baseline No-Agent vs Multi-Agent Closed-Loop)",
        "",
        "| Metric | Baseline (No Agent) | Multi-Agent Closed-Loop |",
        "| --- | --- | --- |",
        f"| Scenarios SLA Healthy | {aggregate['baseline_sla_healthy_count']}/{aggregate['scenarios_total']} | {aggregate['agent_sla_recovered_count']}/{aggregate['scenarios_total']} |",
        f"| Fault Detection F1 (cell-level) | 0.0000 | {aggregate['fault_detection_f1']:.4f} |",
        f"| Root-Cause Accuracy | 0.00% | {aggregate['root_cause_accuracy'] * 100:.1f}% |",
        f"| Mean SLA Recovery Time | Never | {aggregate['mean_sla_recovery_seconds']:.1f} s ({aggregate['mean_sla_recovery_steps']:.2f} steps) |",
        f"| Mean Network Throughput Gain (24-cell avg, 5 fault scenarios) | 0.00% | +{aggregate['mean_throughput_gain_pct_fault_scenarios']:.2f}% |",
        f"| Mean Affected-Cell Throughput Gain (5 fault scenarios) | 0.00% | +{aggregate['mean_affected_cells_throughput_gain_pct']:.2f}% |",
        f"| Night-Time Energy Saved | 0.00% (0.00 kWh/day) | {aggregate['night_energy_saved_pct']:.2f}% ({aggregate['night_energy_saved_kwh_day']:.2f} kWh/day) |",
        f"| Safety Violations (Emergency Call Drop / Bounds) | N/A | {aggregate['safety_violations']} |",
        f"| Simulation Budget Used | 0 | {aggregate['total_simulations_used']}/{aggregate['total_simulations_budget']} ({aggregate['simulation_budget_utilization_pct']}%) |",
        "",
        "## Per-Scenario Breakdown",
        "",
        "| Scenario | Root Cause | F1 | SLA Recovered | Steps | Throughput Gain | Energy Saved | Max eCall Drop | Sims Used |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in scenario_results:
        md_lines.append(
            f"| {r['scenario_id']} | {r['predicted_fault']} ({'OK' if r['root_cause_correct'] else 'MISS'}) "
            f"| {r['detection_f1']:.2f} | {'Yes' if r['agent_sla_recovered'] else 'No'} "
            f"| {r['steps_to_recover']} | {r['throughput_gain_pct']:+.2f}% "
            f"| {r['energy_saved_pct']:+.2f}% | {r['max_emergency_drop_pct']:.3f}% "
            f"| {r['simulations_used']}/{r['simulations_budget']} |"
        )

    md_path = os.path.join(output_dir, "benchmark_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    return report


if __name__ == "__main__":
    rep = run_benchmark()
    agg = rep["aggregate"]
    print("=== Zindi ITU AI Agents for RAN: Benchmark Summary ===")
    print(f"SLA Recovered:      {agg['agent_sla_recovered_count']}/{agg['scenarios_total']} (Baseline: {agg['baseline_sla_healthy_count']}/{agg['scenarios_total']})")
    print(f"Fault Detection F1: {agg['fault_detection_f1']:.4f}")
    print(f"Root-Cause Acc:     {agg['root_cause_accuracy'] * 100:.1f}%")
    print(f"Mean Recovery Time: {agg['mean_sla_recovery_seconds']:.1f} s ({agg['mean_sla_recovery_steps']:.2f} steps)")
    print(f"Mean TP Gain (5f):  +{agg['mean_throughput_gain_pct_fault_scenarios']:.2f}%")
    print(f"Night Energy Saved: {agg['night_energy_saved_pct']:.2f}% ({agg['night_energy_saved_kwh_day']:.2f} kWh/day)")
    print(f"Safety Violations:  {agg['safety_violations']}")
    print(f"Simulations Used:   {agg['total_simulations_used']}/{agg['total_simulations_budget']}")
