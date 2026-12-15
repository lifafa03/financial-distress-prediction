# Deploying the College Financial Distress Monitor

> **Do not publish the application publicly without explicit approval from the author (and supervisor).** The
> dashboard shows named-institution risk estimates; deploy it only to an access-controlled audience until approved.

## What the deployment package contains

`dashboard/tools/make_deploy_package.py` assembles `dist/college_financial_distress_monitor/`, which holds:
- the application (`app.py`, `pages/`, `components/`, `services/`);
- the precomputed artifacts (`artifacts/`, about 14 MB);
- the runtime `requirements.txt` (including matplotlib and fpdf2 for the PDF reports; the PDF font, DejaVu Sans, ships with matplotlib);
- `.streamlit/config.toml`, with usage statistics off;
- the coverage report, demo guide and `SHA256SUMS.txt`.

The package does **not** need the research repository, the raw IPEDS files, model training or any API key. The
modules that import the research code are build-time only and are excluded.

## 1. Local installation and launch

```bash
cd college_financial_distress_monitor
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py                 # opens http://localhost:8501
```

To check the integrity of the package files: `shasum -a 256 -c SHA256SUMS.txt`.

## 2. Streamlit Community Cloud (private app)

1. Put the package folder in a **private** GitHub repository. Do not use the public research repository.
2. At share.streamlit.io, choose **Create app**, then select the repository and branch, with main file `app.py` and
   Python 3.12 (Advanced settings).
3. Before sharing, open **Settings → Sharing** and keep the app **private**: only invited viewers, signing in with
   their email, can open it. Invite the supervisor and reviewers by email.
4. The app needs no secrets.

Free Community Cloud resources are limited. The app's data is about 14 MB and loads into memory once per session
cache, which fits comfortably.

## 3. Institutionally hosted option

Run the package on a university server or virtual machine behind the institution's single sign-on:

```bash
.venv/bin/streamlit run app.py --server.port 8501 --server.address 127.0.0.1
```

- Put an authenticating reverse proxy (for example nginx with the campus SAML/OIDC provider, or Azure App Proxy) in
  front of the app.
- Serve it over HTTPS only.
- Do not expose port 8501 directly.
- Alternatively, run it as a container (`python:3.12-slim`, `pip install -r requirements.txt`, the same command)
  inside the institution's managed platform.

## 4. Access control and privacy

- **Data.** The app contains public IPEDS data and model estimates about institutions. It contains no personal data. It
  does not collect uploads, and with the config above it sends no usage analytics. Streamlit Community Cloud keeps its
  own platform logs.
- **Sensitivity.** Estimates about named institutions can be misread as predictions that a college will close.
  - Keep the app access-controlled.
  - Keep the disclaimer on every page.
  - Keep the one-institution-at-a-time download policy. There is no bulk export of named scores; enabling one needs
    supervisor approval.
- **Updates.** The data and predictions are frozen snapshots. Updating them requires re-running the controlled research
  pipeline and `build_data_mart.py`, then re-validating with the test suite. The app never retrains or ingests data
  automatically.
- **Versioning.** Record the artifact hashes (`SHA256SUMS.txt`) of any deployed version.
