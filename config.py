"""All experiment settings in one place."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    true_theta: tuple[float, float] = (0.5, 1.0)
    think_time: float = 1.0

    prior_low: float = 0.01
    prior_high: float = 10.0

    chains: int = 4
    steps: int = 20_000
    burn_in: int = 5_000

    base_users: int = 2          # K in E1 and E2
    base_snapshots: int = 1000   # D in E1 and E3
    e2_snapshots: tuple[int, ...] = (200, 500, 1000, 5000)
    e3_users: tuple[int, ...] = (2, 5, 10, 20)
    replications: int = 20
    seed: int = 2026
