"""Comprehensive unit and integration test suite for ran_agents (>=14 tests)."""

from __future__ import annotations

import os
import tempfile
import unittest

from benchmark import run_benchmark
from ran_agents import (
    OptimizationAction,
    OptimizationPlan,
    OptimizationPlannerAgent,
    Orchestrator,
    RANSimulator,
    RootCauseAgent,
    SCENARIOS,
    SafetyGuardrailAgent,
    SimulationBudget,
    TelemetryMonitorAgent,
)


class TestRANSimulator(unittest.TestCase):
    def test_topology_has_24_cells_and_symmetric_neighbors(self) -> None:
        sim = RANSimulator()
        self.assertEqual(len(sim.cells), 24)
        urban = [c for c in sim.cells.values() if c.zone == "urban"]
        suburban = [c for c in sim.cells.values() if c.zone == "suburban"]
        self.assertEqual(len(urban), 12)
        self.assertEqual(len(suburban), 12)
        for cid, cfg in sim.cells.items():
            self.assertGreaterEqual(len(cfg.neighbor_ids), 2)
            self.assertNotIn(cid, cfg.neighbor_ids)

    def test_snapshot_and_restore_roundtrip(self) -> None:
        sim = RANSimulator("antenna_mistilt")
        snap = sim.snapshot()
        sim.cells["CELL-06"].electrical_tilt_deg = 2.0
        sim.restore(snap)
        self.assertEqual(sim.cells["CELL-06"].electrical_tilt_deg, 15.0)

    def test_simulation_budget_enforced(self) -> None:
        budget = SimulationBudget(max_simulations=2)
        sim = RANSimulator("sleeping_cell", budget=budget)
        sim.simulate(count_budget=True)
        sim.simulate(count_budget=True)
        with self.assertRaises(RuntimeError):
            sim.simulate(count_budget=True)


class TestIndividualAgents(unittest.TestCase):
    def test_monitor_detects_sleeping_cell_with_alarm_correlation(self) -> None:
        sim = RANSimulator("sleeping_cell")
        kpis, alarms = sim.simulate(count_budget=False)
        anomalies = TelemetryMonitorAgent().detect(kpis, alarms, sim.cells, time_of_day="day")
        sleeping = [a for a in anomalies if a.anomaly_type == "sleeping_cell"]
        self.assertEqual([a.cell_id for a in sleeping], ["CELL-04"])
        self.assertIn("3GPP-RAN-001", sleeping[0].correlated_alarms)

    def test_root_cause_agent_localizes_pci_collision_with_graph_evidence(self) -> None:
        sim = RANSimulator("pci_collision")
        kpis, alarms = sim.simulate(count_budget=False)
        anomalies = TelemetryMonitorAgent().detect(kpis, alarms, sim.cells, time_of_day="day")
        diag = RootCauseAgent().diagnose(anomalies, kpis, alarms, sim.cells)
        self.assertIsNotNone(diag)
        assert diag is not None
        self.assertEqual(diag.fault_type, "pci_conflict")
        self.assertEqual(diag.primary_cells, ["CELL-14", "CELL-17"])
        self.assertGreaterEqual(diag.confidence, 0.90)
        self.assertTrue(any("PCI=128" in ev for ev in diag.evidence))

    def test_planner_bounds_mistilt_step_to_4_degrees(self) -> None:
        sim = RANSimulator("antenna_mistilt")
        kpis, alarms = sim.simulate(count_budget=False)
        anomalies = TelemetryMonitorAgent().detect(kpis, alarms, sim.cells, time_of_day="day")
        diag = RootCauseAgent().diagnose(anomalies, kpis, alarms, sim.cells)
        assert diag is not None
        plan = OptimizationPlannerAgent().plan(diag, kpis, sim.cells)
        self.assertEqual(len(plan.actions), 1)
        self.assertEqual(plan.actions[0].cell_id, "CELL-06")
        self.assertEqual(plan.actions[0].proposed_value, 11.0)


class TestSafetyGuardrailAgent(unittest.TestCase):
    def test_rejects_excessive_tilt_delta(self) -> None:
        sim = RANSimulator("antenna_mistilt")
        kpis, _ = sim.simulate(count_budget=False)
        unsafe_plan = OptimizationPlan(
            fault_type="coverage_hole_mistilt",
            actions=[
                OptimizationAction(
                    cell_id="CELL-06",
                    parameter="electrical_tilt_deg",
                    current_value=15.0,
                    proposed_value=6.0,  # 8 deg delta > 4 deg limit
                    rationale="Unsafe single-step jump",
                )
            ],
            predicted_throughput_gain_pct=10.0,
            predicted_energy_savings_kwh_day=0.0,
            blast_radius="low",
        )
        decision = SafetyGuardrailAgent().evaluate(unsafe_plan, kpis, sim.cells)
        self.assertFalse(decision.approved)
        self.assertEqual(len(decision.approved_actions), 0)
        self.assertEqual(decision.violations_prevented, 1)

    def test_rejects_carrier_sleep_on_busy_daytime_cell(self) -> None:
        sim = RANSimulator("stadium_prb_surge")
        kpis, _ = sim.simulate(count_budget=False)
        unsafe_plan = OptimizationPlan(
            fault_type="energy_waste_night",
            actions=[
                OptimizationAction(
                    cell_id="CELL-01",
                    parameter="carrier_sleep_enabled",
                    current_value=False,
                    proposed_value=True,
                    rationale="Unsafe daytime sleep on congested cell",
                )
            ],
            predicted_throughput_gain_pct=0.0,
            predicted_energy_savings_kwh_day=5.0,
            blast_radius="low",
        )
        decision = SafetyGuardrailAgent().evaluate(unsafe_plan, kpis, sim.cells)
        self.assertFalse(decision.approved)
        self.assertEqual(decision.violations_prevented, 1)
        self.assertIn("PRB", decision.rejected_actions[0]["reason"])

    def test_builds_rollback_plan_and_flags_high_blast_escalation(self) -> None:
        sim = RANSimulator("backhaul_jitter")
        kpis, alarms = sim.simulate(count_budget=False)
        anomalies = TelemetryMonitorAgent().detect(kpis, alarms, sim.cells, time_of_day="day")
        diag = RootCauseAgent().diagnose(anomalies, kpis, alarms, sim.cells)
        assert diag is not None
        plan = OptimizationPlannerAgent().plan(diag, kpis, sim.cells)
        decision = SafetyGuardrailAgent().evaluate(plan, kpis, sim.cells, simulator=sim)
        self.assertTrue(decision.approved)
        self.assertTrue(decision.requires_human_escalation)
        self.assertEqual(len(decision.rollback_plan), len(decision.approved_actions))

    def test_dry_run_rejects_emergency_call_drop_regression(self) -> None:
        sim = RANSimulator("antenna_mistilt")
        # Push CELL-06 near emergency drop edge and propose further worsening tilt (+4 deg -> 15 deg)
        sim.cells["CELL-06"].electrical_tilt_deg = 11.5
        kpis, _ = sim.simulate(count_budget=False)
        bad_plan = OptimizationPlan(
            fault_type="coverage_hole_mistilt",
            actions=[
                OptimizationAction(
                    cell_id="CELL-06",
                    parameter="electrical_tilt_deg",
                    current_value=11.5,
                    proposed_value=15.0,
                    rationale="Worsen coverage hole deliberately",
                )
            ],
            predicted_throughput_gain_pct=0.0,
            predicted_energy_savings_kwh_day=0.0,
            blast_radius="low",
        )
        decision = SafetyGuardrailAgent().evaluate(bad_plan, kpis, sim.cells, simulator=sim)
        self.assertFalse(decision.approved)
        self.assertGreaterEqual(decision.violations_prevented, 1)
        # Simulator must be cleanly restored after dry-run
        self.assertEqual(sim.cells["CELL-06"].electrical_tilt_deg, 11.5)


class TestClosedLoopScenariosAndBenchmark(unittest.TestCase):
    def test_all_six_scenarios_recover_sla_with_zero_violations(self) -> None:
        orch = Orchestrator(max_steps=4, max_simulations=12)
        for scenario_id in SCENARIOS:
            with self.subTest(scenario=scenario_id):
                trace = orch.run_episode(scenario_id)
                self.assertTrue(trace.sla_recovered, f"Scenario {scenario_id} failed to recover SLA")
                self.assertEqual(trace.safety_violations, 0)
                self.assertLessEqual(trace.budget.used_simulations, trace.budget.max_simulations)
                self.assertLessEqual(trace.final_summary["max_emergency_drop_pct"], 0.15)

    def test_antenna_mistilt_takes_two_safe_steps(self) -> None:
        orch = Orchestrator(max_steps=4, max_simulations=12)
        trace = orch.run_episode("antenna_mistilt")
        self.assertTrue(trace.sla_recovered)
        self.assertEqual(trace.steps_taken, 2)

    def test_night_energy_saving_reduces_power_by_over_25_pct(self) -> None:
        orch = Orchestrator(max_steps=4, max_simulations=12)
        trace = orch.run_episode("night_energy_saving")
        self.assertTrue(trace.sla_recovered)
        base_p = trace.baseline_summary["total_power_watts"]
        final_p = trace.final_summary["total_power_watts"]
        saved_pct = (base_p - final_p) / base_p * 100.0
        self.assertGreaterEqual(saved_pct, 25.0)
        self.assertGreaterEqual(trace.final_summary["sleeping_cells"], 6)

    def test_benchmark_report_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            report = run_benchmark(output_dir=tmpdir)
            agg = report["aggregate"]
            self.assertEqual(agg["agent_sla_recovered_count"], 6)
            self.assertEqual(agg["fault_detection_f1"], 1.0)
            self.assertEqual(agg["root_cause_accuracy"], 1.0)
            self.assertEqual(agg["safety_violations"], 0)
            self.assertGreater(agg["mean_throughput_gain_pct_fault_scenarios"], 3.0)
            self.assertGreater(agg["mean_affected_cells_throughput_gain_pct"], 50.0)
            self.assertGreater(agg["night_energy_saved_pct"], 25.0)
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "benchmark_report.json")))
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "benchmark_report.md")))


if __name__ == "__main__":
    unittest.main()
