# The dashboard

This guide covers what the page shows. The [README](../README.md) says what the product does, and [CONTRIBUTING](../.github/CONTRIBUTING.md) says how to start it.

Camera watches an alley, AI analyzes every frame, and fires an evidence email the moment someone dumps trash.

Live feed with real-time bounding boxes (red for people, amber for vehicles), face crop display, plate readout, and a scrolling incident log. Each confirmed dump saves 4 files: full snapshot, face crop, vehicle crop, JSON metadata.

## Saved files

Each confirmed dump writes these files to `evidence_log/`. The names start with a UTC timestamp and the incident id.

| File | Holds |
|---|---|
| `<name>.jpg` | The full snapshot |
| `<name>_face.jpg` | The face crop, when one was found |
| `<name>_vehicle.jpg` | The vehicle crop, when one was found |
| `<name>.json` | The metadata: incident id, time, location, detection and repeat offender result |

The `/evidence` route lists the latest 50 incidents, and `/evidence/<incident id>` returns one.

## Severity and routing

The dumped material sets the severity. Keywords in `config.py` decide the level, and an unclear material counts as MEDIUM.

| Level | Keywords | Email goes to |
|---|---|---|
| CRITICAL | chemical, hazardous, toxic, sewage, biological, medical, asbestos, industrial waste | `ESCALATION_EMAIL` |
| HIGH | construction, debris, rubble, concrete, bricks, metal, tyres, e-waste, electronic | `ESCALATION_EMAIL` |
| MEDIUM | furniture, mattress, appliance, large, bulk | `RECIPIENT_EMAIL` |
| LOW | bag, plastic, household, garbage, litter, food | `RECIPIENT_EMAIL` |
