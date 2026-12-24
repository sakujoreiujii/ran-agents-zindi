"""Closed-loop multi-agent RAN Orchestrator."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .agents import (
    OptimizationPlannerAgent,
    RootCauseAgent,
    SafetyGuardrailAgent,
    TelemetryMonitorAgent,
)
from .models import EpisodeTrace, SimulationBudget
from .simulator import RANSimulator, SCENARIOS


class Orchestrator:
    """Runs end-to-end closed-loop Monitor -> RootCause -> Planner -> SafetyGuardrail -> Apply episodes."""

    SIMULATED_SECONDS_PER_STEP = 15.0

    def __init__(
        self,
        monitor: Optional[TelemetryMonitorAgent] = None,
        root_cause: Optional[RootCauseAgent] = None,
        planner: Optional[OptimizationPlannerAgent] = None,
        guardrail: Optional[SafetyGuardrailAgent] = None,
        max_steps: int = 4,
        max_simulations: int = 12,
    ) -> None:
        self.monitor = monitor or TelemetryMonitorAgent()
        self.root_cause = root_cause or RootCauseAgent()
        self.planner = planner or OptimizationPlannerAgent()
        self.guardrail = guardrail or SafetyGuardrailAgent()
        self.max_steps = max_steps
        self.max_simulations = max_simulations

    def run_episode(self, scenario_id: str) -> EpisodeTrace:
        budget = SimulationBudget(max_simulations=self.max_simulations)
        sim = RANSimulator(scenario_id=scenario_id, budget=budget)
        spec = SCENARIOS[scenario_id]

        # Initial telemetry measurement
        kpis, alarms = sim.simulate(count_budget=True)
        baseline_summary = sim.summarize_kpis(kpis)
        step_logs: List[Dict[str, Any]] = []
        rollback_triggered = False
        safety_violations = 0
        steps_taken = 0

        for step in range(1, self.max_steps + 1):
            if sim.is_sla_healthy(kpis, time_of_day=sim.time_of_day):
                break
            if budget.remaining <= 0:
                break

            steps_taken = step
            budget.record_tool_call(1)
            anomalies = self.monitor.detect(kpis, alarms, sim.cells, time_of_day=sim.time_of_day)
            diagnosis = self.root_cause.diagnose(anomalies, kpis, alarms, sim.cells)

            if diagnosis is None:
                step_logs.append(
                    {
                        "step": step,
                        "anomalies": [],
                        "diagnosis": None,
                        "plan": None,
                        "safety": None,
                        "applied": False,
                        "post_summary": sim.summarize_kpis(kpis),
                    }
                )
                break

            plan = self.planner.plan(diagnosis, kpis, sim.cells)
            safety = self.guardrail.evaluate(plan, kpis, sim.cells, simulator=sim)

            applied = False
            if safety.approved and budget.remaining >= 1:
                pre_snap = sim.snapshot()
                pre_max_emerg = max(k.emergency_call_drop_rate_pct for k in kpis if not k.sleeping)
                sim.apply_actions(safety.approved_actions)
                new_kpis, new_alarms = sim.simulate(count_budget=True)
                post_max_emerg = max(k.emergency_call_drop_rate_pct for k in new_kpis if not k.sleeping)

                # Post-apply safety verification with automatic rollback
                if (
                    post_max_emerg > self.guardrail.MAX_EMERGENCY_DROP_PCT
                    or post_max_emerg > pre_max_emerg + self.guardrail.MAX_EMERGENCY_DROP_INCREASE_PCT
                ):
                    sim.restore(pre_snap)
                    rollback_triggered = True
                    safety_violations += 1
                    applied = False
                else:
                    kpis, alarms = new_kpis, new_alarms
                    applied = True

            step_logs.append(
                {
                    "step": step,
                    "anomalies": [a.to_dict() for a in anomalies],
                    "diagnosis": diagnosis.to_dict(),
                    "plan": plan.to_dict(),
                    "safety": safety.to_dict(),
                    "applied": applied,
                    "post_summary": sim.summarize_kpis(kpis),
                }
            )

            if not applied:
                break

        sla_recovered = sim.is_sla_healthy(kpis, time_of_day=sim.time_of_day)
        final_summary = sim.summarize_kpis(kpis)
        recovery_time = round(steps_taken * self.SIMULATED_SECONDS_PER_STEP, 1) if sla_recovered else -1.0

        return EpisodeTrace(
            scenario=spec,
            steps_taken=steps_taken,
            sla_recovered=sla_recovered,
            recovery_time_seconds=recovery_time,
            rollback_triggered=rollback_triggered,
            safety_violations=safety_violations,
            budget=budget,
            baseline_summary=baseline_summary,
            final_summary=final_summary,
            step_logs=step_logs,
        )
