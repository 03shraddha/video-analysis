# Agent notes for Dumping Watch

Dumping Watch watches a camera feed in the browser and emails evidence when it sees someone dump trash. A FastAPI server runs the stages in `pipeline/`.

## Where to read

- [README](README.md): what the product does, the pipeline diagram, the Agents and Stack tables, and what it needs.
- [CONTRIBUTING](.github/CONTRIBUTING.md): setup, keys, stage order, how the pieces fit.
- [Dashboard guide](docs/dashboard.md): what the page shows, the saved files, severity routing.
- [Changelog](docs/changelog.md): what changed and when.

## Rules for changes

- The repository has no tests. Start the server and check the dashboard loads.
- Keep model names in one place per stage, and update the Agents and Stack tables in the README when one changes.
- Change severity keywords only in `config.py`, then update `docs/dashboard.md`.
- Never commit `.env`, a key or anything in `evidence_log/` except `.gitkeep`. The ignore file already skips the images and JSON.
- Never call the OpenAI API with a real key in a test or a script.
- Keep the README free of commands. Commands go in CONTRIBUTING.
