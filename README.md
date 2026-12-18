<h1 align="center">🗑️ Dumping Watch</h1>

<p align="center"><b>Watches an alley, and emails evidence the moment someone dumps trash.</b></p>

<p align="center"><img src="assets/readme/hero.png" width="900" alt="The Dumping Watch dashboard with a live feed, a detection panel and an incident log"></p>

<p align="center"><a href="https://github.com/03shraddha/video-analysis"><img alt="GitHub stars" src="https://img.shields.io/github/stars/03shraddha/video-analysis?logo=github&label=stars"></a> <a href="https://platform.openai.com"><img alt="works with OpenAI" src="https://img.shields.io/badge/works_with-OpenAI-1e1b4b"></a></p>

## Features

Dumping Watch is an illegal dumping detector for public spaces.

<p align="center">🌙<br><b>Quiet frames cost nothing</b><br>Skips dark, blurry, and empty frames before any API call.</p>

<p align="center">🛺<br><b>Built for India</b><br>Reads MH/KA/DL plates, understands Hindi/Marathi audio.</p>

<p align="center">📁<br><b>Evidence ready for handoff</b><br>Each confirmed dump saves 4 files: full snapshot, face crop, vehicle crop, metadata.</p>

<p align="center">🔁<br><b>Repeat offenders flagged</b><br>Detects repeat offenders (plate + clothing match).</p>

<p align="center">🚨<br><b>Routed by severity</b><br>Classifies severity (CRITICAL/HIGH/MEDIUM/LOW) and routes to the right authority.</p>

## Pipeline

```mermaid
flowchart LR
    CAM[Webcam / IP Camera] --> CA[Capture Agent]
    CA -->|motion detected| DA[Detection Agent]
    CA -->|motion detected| AA[Audio Agent]
    DA --> EA[Evidence Agent]
    AA --> EA
    EA --> EMAIL[Gmail SMTP Email]
```

## Agents

| Agent | Model | Job |
|---|---|---|
| Capture | Python only | Pixel-diff motion + blur/brightness checks. Skips dark, blurry, and empty frames before any API call. |
| Guardrail | gpt-4.1-mini | Pre-screens a frame with motion. Drops frames with no sign of disposal before the detection call. |
| Detection | gpt-5.5 | Draws bounding boxes, reads license plates, crops face and vehicle. |
| Audio | gpt-4o-transcribe + gpt-4.1-mini | Transcribes audio in any Indian language; classifies engine sounds, bag drops, voices. |
| Evidence | Python | Saves face/vehicle crops + JSON. Detects repeat offenders (plate + clothing match). Classifies severity (CRITICAL/HIGH/MEDIUM/LOW) and routes to the right authority. Fires HTML email via Gmail SMTP. |

## Stack

| Layer | Tech |
|---|---|
| Backend | FastAPI + Uvicorn |
| Orchestration | OpenAI Agents SDK |
| Vision | gpt-5.5 (high detail mode) |
| Audio | gpt-4o-transcribe + gpt-4.1-mini |
| Alerts | Gmail SMTP |
| Frontend | WebRTC + Canvas (no framework) |

## Fit

Use it when:

- A fixed camera watches an alley or a lot where people dump trash.
- A ward officer needs a face crop, a plate and a snapshot in an email.

Look elsewhere when:

- You cannot send camera frames to OpenAI.
- You need a facial recognition lookup, because it has none.

You need an OpenAI API key, because the vision and audio models run there. You need a Gmail account with an app password, because the evidence email leaves through it. The browser asks for camera access when the page opens. To install, add the Python packages, copy the example settings file, fill in your keys, and start the server: [CONTRIBUTING](.github/CONTRIBUTING.md) lists each command.

## How it compares

| | [03shraddha/video-analysis](https://github.com/03shraddha/video-analysis) | [LitterBugCam/LitterBug-Algorithm](https://github.com/LitterBugCam/LitterBug-Algorithm) | [MohammedAlamadi/dumpwatch-2.0](https://github.com/MohammedAlamadi/dumpwatch-2.0) |
|---|---|---|---|
| Installation | pip | make | pip |
| Interface | Browser | Command line | Streamlit |
| Input | Live camera | Video file | Video upload |

## Security and limits

Two credentials: an OpenAI API key, which travels in the request header of each analysis call, and a Gmail app password, which logs in to Gmail's mail server to send the evidence email. Both stay in the settings file on your machine. No facial recognition database, no Aadhaar lookup. Pure CCTV-grade evidence package for police handoff.

- ❌ sends a frame to OpenAI that the motion, blur and brightness checks skipped
- ❌ files an incident or sends an email below the confidence threshold
- ❌ updates itself

By default the confidence threshold is 0.70. Set CONFIDENCE_THRESHOLD to change it. The OpenAI Agents SDK also records a trace of each analyzed frame at platform.openai.com/traces, and this repository has no setting to turn that off.
