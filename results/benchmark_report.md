# Benchmark Report: Multi-Agent Closed-Loop 5G RAN

## Aggregate Metrics (Baseline No-Agent vs Multi-Agent Closed-Loop)

| Metric | Baseline (No Agent) | Multi-Agent Closed-Loop |
| --- | --- | --- |
| Scenarios SLA Healthy | 0/6 | 6/6 |
| Fault Detection F1 (cell-level) | 0.0000 | 1.0000 |
| Root-Cause Accuracy | 0.00% | 100.0% |
| Mean SLA Recovery Time | Never | 20.0 s (1.33 steps) |
| Mean Network Throughput Gain (24-cell avg, 5 fault scenarios) | 0.00% | +3.74% |
| Mean Affected-Cell Throughput Gain (5 fault scenarios) | 0.00% | +1815.86% |
| Night-Time Energy Saved | 0.00% (0.00 kWh/day) | 26.75% (45.91 kWh/day) |
| Safety Violations (Emergency Call Drop / Bounds) | N/A | 0 |
| Simulation Budget Used | 0 | 22/72 (30.6%) |

## Per-Scenario Breakdown

| Scenario | Root Cause | F1 | SLA Recovered | Steps | Throughput Gain | Energy Saved | Max eCall Drop | Sims Used |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sleeping_cell | sleeping_cell (OK) | 1.00 | Yes | 1 | +4.54% | +0.12% | 0.030% | 3/12 |
| stadium_prb_surge | prb_congestion (OK) | 1.00 | Yes | 1 | +4.81% | -1.38% | 0.030% | 3/12 |
| pci_collision | pci_conflict (OK) | 1.00 | Yes | 1 | +5.16% | +0.00% | 0.030% | 3/12 |
| backhaul_jitter | backhaul_jitter (OK) | 1.00 | Yes | 1 | +1.57% | -0.98% | 0.030% | 3/12 |
| antenna_mistilt | coverage_hole_mistilt (OK) | 1.00 | Yes | 2 | +2.60% | +0.01% | 0.030% | 5/12 |
| night_energy_saving | energy_waste_night (OK) | 1.00 | Yes | 2 | +2.62% | +26.75% | 0.030% | 5/12 |
