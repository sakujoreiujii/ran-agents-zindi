"""Core data models for the multi-agent RAN closed-loop system."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class CellConfig:
    """Radio configuration for a single 5G/LTE sector cell."""

    cell_id: str
    site_id: str
    sector: int
    zone: str  # "urban" or "suburban"
    azimuth_deg: int
    pci: int
    electrical_tilt_deg: float = 6.0
    tx_power_dbm: float = 43.0
    handover_hysteresis_db: float = 3.0
    handover_ttt_ms: int = 160
    cio_offset_db: float = 0.0
    carrier_sleep_enabled: bool = False
    neighbor_ids: List[str] = field(default_factory=list)
    grid_q: int = 0
    grid_r: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CellKPI:
    """Measured telemetry KPIs for a single cell at one time step."""

    cell_id: str
    zone: str
    rsrp_dbm: float
    sinr_db: float
    prb_utilization_pct: float
    dl_throughput_mbps: float
    ho_failure_rate_pct: float
    call_drop_rate_pct: float
    emergency_call_drop_rate_pct: float
    backhaul_jitter_ms: float
    power_watts: float
    active_ues: int
    sleeping: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Alarm:
    """3GPP-style network management alarm."""

    alarm_id: str
    cell_id: str
    code: str
    severity: str  # "critical", "major", "minor", "info"
    description: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Anomaly:
    """KPI anomaly detected by TelemetryMonitorAgent."""

    cell_id: str
    anomaly_type: str
    severity: str
    z_score: float
    metric: str
    observed_value: float
    baseline_value: float
    correlated_alarms: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RootCauseDiagnosis:
    """Fault localization output from RootCauseAgent."""

    fault_type: str
    primary_cells: List[str]
    impacted_neighbors: List[str]
    confidence: float
    evidence: List[str]
    three_gpp_ref: str
    summary: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OptimizationAction:
    """Single atomic RAN parameter modification."""

    cell_id: str
    parameter: str
    current_value: Any
    proposed_value: Any
    rationale: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OptimizationPlan:
    """Proposed multi-cell RAN optimization plan."""

    fault_type: str
    actions: List[OptimizationAction]
    predicted_throughput_gain_pct: float
    predicted_energy_savings_kwh_day: float
    blast_radius: str  # "low", "medium", "high"
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SafetyDecision:
    """Guardrail evaluation result from SafetyGuardrailAgent."""

    approved: bool
    approved_actions: List[OptimizationAction]
    rejected_actions: List[Dict[str, Any]]
    rollback_plan: List[OptimizationAction]
    requires_human_escalation: bool
    escalation_reason: Optional[str]
    safety_checks: List[str]
    violations_prevented: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SimulationBudget:
    """Tracks simulation and tool-call efficiency (aligned with Zindi GiuliaAPI limits)."""

    max_simulations: int = 12
    used_simulations: int = 0
    tool_calls: int = 0

    def consume_simulation(self, count: int = 1) -> None:
        if self.used_simulations + count > self.max_simulations:
            raise RuntimeError(
                f"Simulation budget exceeded ({self.used_simulations + count} > {self.max_simulations})"
            )
        self.used_simulations += count
        self.tool_calls += count

    def record_tool_call(self, count: int = 1) -> None:
        self.tool_calls += count

    @property
    def remaining(self) -> int:
        return max(0, self.max_simulations - self.used_simulations)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ScenarioSpec:
    """Metadata and ground truth for one benchmark scenario."""

    scenario_id: str
    title: str
    description: str
    time_of_day: str  # "day" or "night"
    ground_truth_fault: str
    ground_truth_cells: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EpisodeTrace:
    """Complete closed-loop execution trace for one scenario."""

    scenario: ScenarioSpec
    steps_taken: int
    sla_recovered: bool
    recovery_time_seconds: float
    rollback_triggered: bool
    safety_violations: int
    budget: SimulationBudget
    baseline_summary: Dict[str, float]
    final_summary: Dict[str, float]
    step_logs: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scenario": self.scenario.to_dict(),
            "steps_taken": self.steps_taken,
            "sla_recovered": self.sla_recovered,
            "recovery_time_seconds": self.recovery_time_seconds,
            "rollback_triggered": self.rollback_triggered,
            "safety_violations": self.safety_violations,
            "budget": self.budget.to_dict(),
            "baseline_summary": self.baseline_summary,
            "final_summary": self.final_summary,
            "step_logs": self.step_logs,
        }
