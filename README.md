PlantPulse ⚙️

Predictive maintenance for industrial machines: fix them before they break.

Unplanned downtime is one of the most expensive problems in manufacturing. A single stopped assembly line can cost tens of thousands of dollars per hour. PlantPulse reads sensor data from a fleet of machines, uses machine learning to predict which ones are close to failing, and shows the money saved by servicing them early.

Features

• Live fleet dashboard with 12 simulated machines streaming temperature, vibration, pressure and RPM
• Failure risk prediction from a Random Forest model trained on sensor wear patterns
• Business impact tracking that compares downtime cost avoided with money lost to breakdowns
• One-click service scheduling that resets a machine and logs the savings
• Explainable AI that shows which sensor readings drive failures most
• REST API for plugging in real IoT sensors
• Automatic light and dark mode

Tech Stack

Python · FastAPI · scikit-learn · NumPy · JavaScript · Chart.js

Run It

pip install -r requirements.txt
uvicorn app:app --reload

Open http://127.0.0.1:8000 for the dashboard, or /docs for the interactive API.

API

Method
GET
Endpoint
/api/fleet
Description
All machines, risk scores and business metrics
POST
/api/machines/{id}/service
Service a machine and record the savings
POST
/api/predict
Predict failure risk from your own sensor readings

Example:

curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"temperature":82,"vibration":4.9,"pressure":88,"rpm":1360,"hours_since_service":1700}'

How It Works

1. Sensor readings are generated from a wear model: the longer a machine runs without service, the hotter and shakier it gets.
2. A Random Forest classifier learns how those readings relate to failure within the next week.
3. Every 2 seconds the plant moves forward in time, and each machine gets a fresh risk score.
4. Machines left in a critical state can break down, which costs 8 hours of downtime. Servicing them early costs only 1.5 hours.

Ideas to Extend

• Connect real sensors through an Arduino or ESP32 posting to /api/predict
• Send alerts to email or Slack when a machine turns critical
• Store sensor history in MongoDB
