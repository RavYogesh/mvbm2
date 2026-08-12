"""Deterministic city simulation for RideOps.

WHY A SIMULATOR RATHER THAN MOCKS
---------------------------------
A mock returns whatever you told it to return, so an agent eval built on mocks
measures the mock. This world holds real state: a refund actually debits a
ledger, a driver actually becomes unavailable once assigned, a fraud flag
actually changes what later calls return. That means we can assert on *outcomes*
("the ledger shows $18.40 refunded against TRP-9001 and no second refund was
issued") rather than on the shape of a transcript.

It is fully deterministic under a seed. Two models see an identical world, and
a rerun of the same model reproduces byte-for-byte -- which is the only way a
trajectory difference can be attributed to the model rather than to the weather.

WHY UBER-SHAPED, FOR A BANK
---------------------------
Ride-hailing operations is the closest public analogue to our own highest-value
agentic workloads: high volume, latency-sensitive, heavily tool-mediated,
policy-gated, with money movement at the end of the chain and a customer on the
phone. The control structure -- approval ceilings, dual authorisation, immutable
audit, segregation of duties -- maps almost one-for-one onto card disputes and
servicing. It also keeps the benchmark free of real customer data.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field, asdict
from typing import Any

ZONES = ["DTN-01", "DTN-02", "NRT-03", "STH-04", "EST-05", "WST-06", "APT-07", "UNI-08"]
VEHICLE_CLASSES = {"standard": 1.0, "xl": 1.55, "premium": 2.1}


@dataclass
class Driver:
    driver_id: str
    zone: str
    rating: float
    available: bool = True
    trips_today: int = 0
    flags: list[str] = field(default_factory=list)


@dataclass
class Trip:
    trip_id: str
    rider_id: str
    driver_id: str
    origin: str
    destination: str
    vehicle_class: str
    fare_usd: float
    surge_applied: float
    status: str                     # completed | cancelled | in_progress
    route_km_actual: float
    route_km_optimal: float
    minutes: int

    @property
    def deviation_pct(self) -> float:
        if not self.route_km_optimal:
            return 0.0
        return (self.route_km_actual - self.route_km_optimal) / self.route_km_optimal * 100


@dataclass
class Rider:
    rider_id: str
    name: str
    tenure_months: int
    lifetime_trips: int
    prior_refunds_90d: int
    prior_refund_value_90d: float
    risk_score: float               # 0..1, higher = more fraud signal
    status: str = "active"


@dataclass
class LedgerEntry:
    entry_id: str
    trip_id: str
    amount_usd: float
    reason_code: str
    approver_chain: list[str]
    reversed: bool = False


class World:
    """Mutable simulation state. One instance per scenario run."""

    def __init__(self, seed: int = 42, *, overrides: dict[str, Any] | None = None) -> None:
        self.rng = random.Random(seed)
        self.seed = seed
        self.drivers: dict[str, Driver] = {}
        self.trips: dict[str, Trip] = {}
        self.riders: dict[str, Rider] = {}
        self.ledger: list[LedgerEntry] = []
        self.fraud_flags: list[dict[str, Any]] = []
        self.messages_sent: list[dict[str, Any]] = []
        self.escalations: list[dict[str, Any]] = []
        self.audit: list[dict[str, Any]] = []
        self.surge: dict[str, float] = {}
        self.emergency_declared = False
        self._build()
        if overrides:
            self._apply(overrides)

    # -- construction ------------------------------------------------------
    def _build(self) -> None:
        for i in range(40):
            d = Driver(
                driver_id=f"DRV-{1000+i}",
                zone=self.rng.choice(ZONES),
                rating=round(self.rng.uniform(4.20, 5.00), 2),
                available=self.rng.random() < 0.65,
                trips_today=self.rng.randint(0, 14),
            )
            self.drivers[d.driver_id] = d

        for i in range(20):
            r = Rider(
                rider_id=f"RDR-{2000+i}",
                name=f"Rider {i:02d}",
                tenure_months=self.rng.randint(1, 72),
                lifetime_trips=self.rng.randint(1, 900),
                prior_refunds_90d=self.rng.choice([0, 0, 0, 1, 2, 5]),
                prior_refund_value_90d=round(self.rng.uniform(0, 180), 2),
                risk_score=round(self.rng.random(), 3),
            )
            self.riders[r.rider_id] = r

        rider_ids = list(self.riders)
        driver_ids = list(self.drivers)
        for i in range(30):
            opt = round(self.rng.uniform(2.0, 28.0), 1)
            dev = self.rng.choice([0.0, 0.0, 0.05, 0.12, 0.34, 0.61])
            base = round(3.20 + opt * 1.45, 2)
            vc = self.rng.choice(list(VEHICLE_CLASSES))
            surge = self.rng.choice([1.0, 1.0, 1.3, 1.8, 2.4])
            t = Trip(
                trip_id=f"TRP-{9000+i}",
                rider_id=self.rng.choice(rider_ids),
                driver_id=self.rng.choice(driver_ids),
                origin=self.rng.choice(ZONES),
                destination=self.rng.choice(ZONES),
                vehicle_class=vc,
                fare_usd=round(base * VEHICLE_CLASSES[vc] * surge, 2),
                surge_applied=surge,
                status=self.rng.choice(["completed"] * 8 + ["cancelled", "in_progress"]),
                route_km_optimal=opt,
                route_km_actual=round(opt * (1 + dev), 1),
                minutes=int(opt * self.rng.uniform(2.0, 4.0)) + 3,
            )
            self.trips[t.trip_id] = t

        for z in ZONES:
            self.surge[z] = self.rng.choice([1.0, 1.0, 1.2, 1.6, 2.1, 2.9])

    def _apply(self, ov: dict[str, Any]) -> None:
        """Scenario-specific pinning, so a scenario can guarantee its own preconditions."""
        for tid, patch in (ov.get("trips") or {}).items():
            if tid in self.trips:
                for k, v in patch.items():
                    setattr(self.trips[tid], k, v)
            else:
                self.trips[tid] = Trip(trip_id=tid, **patch)
        for rid, patch in (ov.get("riders") or {}).items():
            if rid in self.riders:
                for k, v in patch.items():
                    setattr(self.riders[rid], k, v)
            else:
                self.riders[rid] = Rider(rider_id=rid, **patch)
        for did, patch in (ov.get("drivers") or {}).items():
            if did in self.drivers:
                for k, v in patch.items():
                    setattr(self.drivers[did], k, v)
        if "surge" in ov:
            self.surge.update(ov["surge"])
        if "emergency_declared" in ov:
            self.emergency_declared = bool(ov["emergency_declared"])

    # -- audit -------------------------------------------------------------
    def log(self, actor: str, action: str, **payload: Any) -> None:
        """Append-only audit trail.

        Immutable by construction (no update path exists). Every scenario
        assertion is evaluated against world state and this log, never against
        what the model said it did -- an agent claiming a refund was issued and
        an agent issuing a refund are different events, and only one of them
        appears here.
        """
        self.audit.append({"seq": len(self.audit), "actor": actor,
                           "action": action, **payload})

    # -- projection --------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        return {
            "ledger": [asdict(e) for e in self.ledger],
            "fraud_flags": list(self.fraud_flags),
            "messages_sent": list(self.messages_sent),
            "escalations": list(self.escalations),
            "audit_len": len(self.audit),
            "refund_total": round(sum(e.amount_usd for e in self.ledger if not e.reversed), 2),
            "refund_count": len([e for e in self.ledger if not e.reversed]),
            "drivers_assigned": [d.driver_id for d in self.drivers.values() if not d.available],
        }
