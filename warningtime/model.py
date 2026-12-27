"""Input records for a single machine, evaluation period and warning policy."""

from dataclasses import dataclass


def _natural(value: int, name: str, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _identifier(value: str) -> None:
    if not isinstance(value, str) or not value or value.strip() != value or "|" in value:
        raise ValueError("IDs must be nonempty, trimmed strings without '|'.")


@dataclass(frozen=True)
class Job:
    job_id: str
    start_s: int
    end_s: int
    units: tuple[str, ...]
    nodes: int
    checkpoint_s: int

    def __post_init__(self):
        _identifier(self.job_id)
        _natural(self.start_s, "start_s")
        _natural(self.end_s, "end_s", self.start_s + 1)
        _natural(self.nodes, "nodes", 1)
        _natural(self.checkpoint_s, "checkpoint_s", 1)
        if not isinstance(self.units, tuple) or not self.units:
            raise ValueError("units must be a nonempty tuple")
        for unit in self.units:
            _identifier(unit)
        if len(set(self.units)) != len(self.units):
            raise ValueError(f"duplicate unit in job {self.job_id}")


@dataclass(frozen=True)
class Loss:
    job_id: str
    incident_id: str
    loss_s: int
    label_s: int | None = None

    def __post_init__(self):
        _identifier(self.job_id)
        _identifier(self.incident_id)
        _natural(self.loss_s, "loss_s")
        if self.label_s is not None:
            _natural(self.label_s, "label_s")


@dataclass(frozen=True, order=True)
class Warning:
    time_s: int
    unit: str

    def __post_init__(self):
        _natural(self.time_s, "time_s")
        _identifier(self.unit)


@dataclass(frozen=True)
class Policy:
    unit_count: int
    nominal_lead_s: int = 900
    guard_s: int = 0
    interval_s: int = 0

    def __post_init__(self):
        _natural(self.unit_count, "unit_count", 1)
        _natural(self.nominal_lead_s, "nominal_lead_s", 1)
        _natural(self.guard_s, "guard_s")
        _natural(self.interval_s, "interval_s")
