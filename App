"""
PlantPulse - Predictive Maintenance for Industrial Machines
------------------------------------------------------------
Unplanned machine failures cost manufacturers tens of thousands of dollars
per hour of downtime. PlantPulse watches sensor data from a fleet of machines,
predicts which ones are likely to fail soon, and shows how much money is saved
by servicing them before they break.

Run:  uvicorn app:app --reload   then open http://127.0.0.1:8000
"""

import random
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------- config
FEATURES = ["temperature", "vibration", "pressure", "rpm", "hours_since_service"]
DOWNTIME_COST_PER_HOUR = 22_000   # USD, typical for an assembly line
UNPLANNED_REPAIR_HOURS = 8        # a breakdown takes the line down for hours
PLANNED_SERVICE_HOURS = 1.5       # a scheduled service is quick
TICK_SECONDS = 2                  # how often the simulated plant moves forward


# ---------------------------------------------------------------- sensor physics
def sensor_readings(hours, rng):
    """Turn machine wear (hours since last service) into realistic sensor values."""
    wear = np.clip(hours / 2000 + rng.normal(0, 0.08, np.shape(hours)), 0, None)
    return np.column_stack([
        60 + 25 * wear + rng.normal(0, 3, np.shape(hours)),          # temperature °C
        1.5 + 4 * wear**2 + rng.normal(0, 0.4, np.shape(hours)),     # vibration mm/s
        100 - 15 * wear + rng.normal(0, 4, np.shape(hours)),         # pressure psi
        1500 - 200 * wear + rng.normal(0, 30, np.shape(hours)),      # rpm
        hours,
    ])


# ---------------------------------------------------------------- model training
def build_training_data(n=6000, seed=7):
    rng = np.random.default_rng(seed)
    hours = rng.uniform(0, 2200, n)
    X = sensor_readings(hours, rng)
    temp, vib, hrs = X[:, 0], X[:, 1], X[:, 4]
    logit = -7 + 0.09 * (temp - 60) + 0.9 * (vib - 1.5) + 0.0018 * hrs
    failed_within_week = rng.random(n) < 1 / (1 + np.exp(-logit))
    return X, failed_within_week.astype(int)


X, y = build_training_data()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)
model = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=1)
model.fit(X_train, y_train)
MODEL_ACCURACY = round(accuracy_score(y_test, model.predict(X_test)) * 100, 1)
FEATURE_IMPORTANCE = dict(zip(FEATURES, model.feature_importances_.round(3).tolist()))


def failure_risk(row):
    return float(model.predict_proba(np.array(row).reshape(1, -1))[0, 1])


# ---------------------------------------------------------------- plant simulation
MACHINE_TYPES = ["CNC Mill", "Hydraulic Press", "Conveyor Motor", "Robotic Arm",
                 "Injection Molder", "Air Compressor"]


class Plant:
    def __init__(self, size=12):
        self.rng = np.random.default_rng()
        self.machines = [
            {
                "id": i + 1,
                "name": f"{MACHINE_TYPES[i % len(MACHINE_TYPES)]} {i // len(MACHINE_TYPES) + 1}",
                "line": f"Line {chr(65 + i % 3)}",
                "hours": float(random.uniform(100, 1600)),
            }
            for i in range(size)
        ]
        self.cost_avoided = 0.0
        self.downtime_cost = 0.0
        self.failures = 0
        self.services = 0
        self.events = []
        self.history = []
        self.last_tick = 0.0
        self.tick(force=True)

    def log(self, text, kind):
        self.events.insert(0, {"time": time.strftime("%H:%M:%S"), "text": text, "kind": kind})
        self.events = self.events[:12]

    def tick(self, force=False):
        if not force and time.time() - self.last_tick < TICK_SECONDS:
            return
        self.last_tick = time.time()
        for m in self.machines:
            m["hours"] += float(self.rng.uniform(4, 18))
            reading = sensor_readings(np.array([m["hours"]]), self.rng)[0]
            m["readings"] = dict(zip(FEATURES, reading.round(1).tolist()))
            m["risk"] = round(failure_risk(reading), 3)
            m["status"] = ("critical" if m["risk"] >= 0.6 else
                           "watch" if m["risk"] >= 0.3 else "healthy")
            # A machine left in critical state may break down for real
            if m["risk"] > 0.75 and self.rng.random() < 0.08:
                cost = UNPLANNED_REPAIR_HOURS * DOWNTIME_COST_PER_HOUR
                self.downtime_cost += cost
                self.failures += 1
                m["hours"] = 0.0
                self.log(f"{m['name']} broke down: ${cost:,.0f} lost", "failure")
        avg = sum(m["risk"] for m in self.machines) / len(self.machines)
        self.history.append({"t": time.strftime("%H:%M:%S"), "risk": round(avg * 100, 1)})
        self.history = self.history[-40:]

    def service(self, machine_id):
        m = next((m for m in self.machines if m["id"] == machine_id), None)
        if m is None:
            raise HTTPException(404, "Machine not found")
        saved = (UNPLANNED_REPAIR_HOURS - PLANNED_SERVICE_HOURS) * DOWNTIME_COST_PER_HOUR * m["risk"]
        self.cost_avoided += saved
        self.services += 1
        m["hours"] = 0.0
        self.log(f"{m['name']} serviced: ~${saved:,.0f} risk avoided", "service")
        self.tick(force=True)
        return m

    def snapshot(self):
        self.tick()
        healthy = sum(m["status"] == "healthy" for m in self.machines)
        return {
            "machines": sorted(self.machines, key=lambda m: -m["risk"]),
            "summary": {
                "fleet_health": round(healthy / len(self.machines) * 100),
                "at_risk": sum(m["status"] == "critical" for m in self.machines),
                "cost_avoided": round(self.cost_avoided),
                "downtime_cost": round(self.downtime_cost),
                "failures": self.failures,
                "services": self.services,
            },
            "history": self.history,
            "events": self.events,
            "model": {"accuracy": MODEL_ACCURACY, "importance": FEATURE_IMPORTANCE},
        }


plant = Plant()

# ---------------------------------------------------------------- API
app = FastAPI(title="PlantPulse", description="Predictive maintenance API")


class Reading(BaseModel):
    temperature: float
    vibration: float
    pressure: float
    rpm: float
    hours_since_service: float


@app.get("/")
def dashboard():
    return FileResponse(Path(__file__).parent / "index.html")


@app.get("/api/fleet")
def fleet():
    return plant.snapshot()


@app.post("/api/machines/{machine_id}/service")
def service(machine_id: int):
    return plant.service(machine_id)


@app.post("/api/predict")
def predict(r: Reading):
    risk = failure_risk([getattr(r, f) for f in FEATURES])
    return {
        "failure_risk": round(risk, 3),
        "recommendation": ("Service immediately" if risk >= 0.6 else
                           "Schedule service this week" if risk >= 0.3 else
                           "No action needed"),
    }
