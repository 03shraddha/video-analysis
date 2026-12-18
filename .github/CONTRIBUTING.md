# Contributing to Dumping Watch

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in your keys
uvicorn app:app --reload
```

Open `localhost:8000` and grant camera access.

The status in the page header needs the `websockets` package. `requirements.txt` does not list it, so run `pip install websockets` if the header says reconnecting.

## Keys needed

| Variable | Needed | What it does |
|---|---|---|
| `OPENAI_API_KEY` | Yes | Calls the vision, audio and guardrail models. The app stops at start without it. |
| `GMAIL_APP_PASSWORD` | Yes, for email | Logs in to Gmail's mail server to send the evidence email. Without it the email is skipped. |
| `FROM_EMAIL` | Yes, for email | The Gmail address that sends the email. |
| `RECIPIENT_EMAIL` | Yes, for email | Receives the evidence email. |
| `LOCATION_LABEL` | Optional | Names the camera location in the dashboard and the email. Default `Unknown Location`. |
| `ESCALATION_EMAIL` | Optional | Receives CRITICAL/HIGH severity alerts. Falls back to `RECIPIENT_EMAIL`. |
| `CONFIDENCE_THRESHOLD` | Optional | The least confidence that files an incident. Default `0.70`. |
| `SENDGRID_API_KEY` | Optional | Only the `/health` route reads it. No email goes through SendGrid. |

## Stage order

The README draws the pipeline as a diagram. This is the same flow as a table. Each stage runs in `app.py` on `POST /analyze`.

| Step | Stage | What happens |
|---|---|---|
| 1 | Capture | Webcam / IP Camera frames arrive from the browser. The capture agent checks motion, blur and brightness. |
| 2 | Guardrail | A cheap model pre-screens a frame with motion for any disposal activity. |
| 3 | Detection and Audio | Both run at the same time, and only on frames that passed motion detected and the guardrail. |
| 4 | Confidence gate | A detection below the confidence threshold files nothing. |
| 5 | Evidence | Saves the files, checks for repeat offenders, and sends the email. |

## Agents and stack

The Agents table and the Stack table are in the [README](../README.md).

## How the pieces fit

The browser captures a frame and a short audio clip every 2.5 seconds and posts them to the server. The server runs the stages in order and pushes each state change to the browser over a WebSocket, so the page can draw boxes and show the incident log. Models and settings sit in the files below.

| Piece | File | Job |
|---|---|---|
| Server | `app.py` | Serves the dashboard, runs the stages, and broadcasts progress |
| Settings | `config.py` | Reads `.env` and holds the severity keywords |
| Schemas | `models/schemas.py` | Pydantic shapes passed between the stages |
| Capture | `pipeline/capture_agent.py` | Motion, blur and brightness checks |
| Guardrails | `pipeline/guardrails.py` | The pre-screen and the confidence gate |
| Detection | `pipeline/detection_agent.py` | Vision call, boxes, plates, crops |
| Audio | `pipeline/audio_agent.py` | Transcript and sound class |
| Evidence | `pipeline/evidence_agent.py` | Saved files, repeat offender check, email |
| Dashboard | `templates/index.html`, `static/terminal.css` | The live page |
| Email | `templates/evidence_email.html` | The email body |
| Output | `evidence_log/` | Where each incident's files land |

## More

The [dashboard guide](../docs/dashboard.md) and the [changelog](../docs/changelog.md) sit in `docs`. The [README](../README.md) holds the overview.
