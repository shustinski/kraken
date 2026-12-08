# Kraken

Документация проекта (открывается как Obsidian vault): [docs/README.md](docs/README.md).

Kraken is a clean-architecture project manager for sparse frame grids. It can
run as an offline, single-writer Desktop application or as a PostgreSQL-backed
shared service. Contour, NeuralImage and the remaining applications stay
isolated plugins and exchange only versioned manifests through Kraken Agent.

## Layout

```text
src/
  kraken_manager/        # domain, application, infrastructure, Qt presentation
  kraken_hub/
  kraken_server/
  kraken_agent/
  kraken_core/           # technical runtime and plugin wire protocol

blob_gateway/            # Rust high-throughput immutable blob data plane

plugins/
  neuralimage/
    pyproject.toml
    README.md
    src/...
    tests/...
    resources/...
    packaging/...
    scripts/
  contour/
    pyproject.toml
    README.md
    src/...
    tests/...
    resources/...
    packaging/...
    scripts/
  krona/
    pyproject.toml
    README.md
    src/...
    tests/...
    resources/...
    packaging/...
    scripts/
  csliser/
    pyproject.toml
    README.md
    src/...
    tests/...
    resources/...
    packaging/...
    scripts/
  karakal/
    pyproject.toml
    README.md
    src/...
    tests/...
    resources/...
    packaging/...
    scripts/
  cartograph/
    pyproject.toml
    README.md
    src/...
    tests/...
    resources/...
```

The active plugin package names are `neuralimage`, `contour`, `krona`,
`csliser`, `karakal`, and `cartograph`.

## UV Setup

Install only the profiles needed on a workstation:

```powershell
uv sync --extra desktop --extra agent --extra registration --extra electrical
```

For a server with PostgreSQL and reports:

```powershell
uv sync --extra server --extra postgres --extra reports --extra packages --extra agent --extra registration --extra electrical
```

Install root development tools (this also includes the Desktop test runtime):

```powershell
uv sync --extra dev
```

If `uv` warns that hardlinks are unavailable, use copy mode:

```powershell
uv sync --link-mode=copy
```

## Shared catalog (optional)

To list/create shared PostgreSQL projects from Desktop, set:

```powershell
$env:KRAKEN_SERVER_URL = "http://127.0.0.1:8080"
$env:KRAKEN_GITLAB_TOKEN = "<gitlab-access-token>"
$env:KRAKEN_GITLAB_ISSUER = "https://gitlab.example.com"
```

The create-project dialog then offers **Kraken Server PostgreSQL**. Live updates
arrive over `/api/v1/ws` (outbox wake + refetch). Local filesystem projects keep
working without these variables.

## Plugin UV Setup

Each plugin is also an independent Python project. Initialize a plugin
environment from its folder:

```powershell
cd plugins\krona
uv sync
uv run python -m krona --help
```

With development dependencies:

```powershell
cd plugins\contour
uv sync --extra dev
uv run pytest
```

The plugins that use shared Kraken code declare `kraken` as a workspace
dependency, so `uv sync` inside the plugin also installs the root
`kraken_core` package.

## Run

Create the first workstation account (there is no self-registration), then
start Desktop:

```powershell
uv run kraken-admin bootstrap-local --username admin --display-name "Administrator"
uv run kraken-hub
```

The previous plugin-only launcher remains available behind
`kraken-hub --legacy-launcher`; `--list` lists registered plugins.

Production server startup is fail-closed. Run Alembic first and select the
built-in composition as documented in
[`docs/deployment/server.md`](docs/deployment/server.md). Ephemeral state is
available only with an explicit `kraken-server --development`.

Windows production packages are built with `packaging/build_windows.ps1`.
The build script compiles the Rust Blob Gateway in release mode and includes
`KrakenBlobGateway.exe` in the server package.
`KrakenAdminSetup` installs the Kraken Admin GUI (Start → Kraken → Kraken Admin)
and initializes migrations, a DPAPI-protected configuration,
the first Server Administrator and the Windows service; workstation users only
install `KrakenDesktopSetup` and enter the HTTPS server address and their
Kraken credentials. Neither package requires Python or `uv` at runtime.

For a local test, no SQL or connection URL is required: run
`KrakenAdmin.exe init`. Ready-to-run PowerShell workflows and
annotated local/production configuration examples are shipped in the
`scripts` and `config` directories. `KrakenAdmin.exe --help` lists every
operator command with arguments and examples.

Kraken Agent uses a durable local SQLite queue and authenticated loopback
channel. Start it with `kraken-agent`; its registry determines which V1 plugin
operations may run.

Karakal can also run as a partitioned headless analysis Worker while retaining
its autonomous standalone SQLite history. Setup, Agent registry, result
contracts and reproducibility are described in
[`docs/karakal-analysis.md`](docs/karakal-analysis.md).

The Desktop project catalog supports audited rename/archive/restore, managed
directory imports with `<x>_<y>`, row-major or regex mapping, sparse matrix
statuses, representation switching, activity reports, integrity scans and
canonical backup/restore bundles. Managed files are copied into the immutable
SHA-256 BlobStore; a source folder is never treated as the authoritative
project state.

The project workspace uses the shared virtualized frame matrix. Its thumbnail
cache is storage-neutral and supports `sqlite://`, `files://`, and `memory://`
adapters; see [`docs/frame-matrix.md`](docs/frame-matrix.md).

Shared mutations under `/api/v1` require `Idempotency-Key`, optimistic
`If-Match`, and an authenticated principal whose Kraken project role allows
the action. Server-local accounts are the primary identity and may change
shared projects. GitLab is optional: when an issuer is configured, those
mutations also require a live GitLab `userinfo` check. Project, layer,
representation and ACL lifecycle changes all emit versioned audit events.

Kraken Hub checks for its own updates at startup when an update manifest is
configured. Set it in the Hub with **Update source…**, pass
`--update-url https://example.org/kraken/version.json`, or set the
`KRAKEN_UPDATE_URL` environment variable. A choice of **Later** suppresses the
same offer only for the current process; it is offered again after the next
launch.

**Plugins** — always from that plugin’s directory (separate `uv sync` per plugin the first time):

```powershell
cd plugins\contour
uv sync
uv run python -m contour
```

Same pattern for `krona`, `neuralimage`, `csliser`, `karakal`, `cartograph` (replace the folder and module name). Do not set `PYTHONPATH` by hand for normal use; `uv` installs dependencies.

### Debugging in VS Code / Cursor

1. In the repo root: `uv sync --extra dev` (creates `.venv`; add `--extra server --extra postgres` before debugging the server).
2. **Python: Select Interpreter** → `.\.venv\Scripts\python.exe` (or `.venv/bin/python` on Linux/macOS), **not** `Program Files\Python...`.
3. **Run and Debug** → one of the configurations below → F5. Each configuration points at this `.venv`.

| Configuration | Process |
|---|---|
| Kraken Server (development) | `kraken-server --development` on `127.0.0.1:8080`, no PostgreSQL |
| Kraken Server (local config) | `kraken-server --config` at the local `server.toml` written by `kraken-admin init` |
| Kraken Admin | `kraken-admin` local window connected to the server database |
| Kraken Hub | Desktop |
| Kraken Project Manager (dev auto-login) | Desktop with a local `vscode` account |
| Kraken Agent | Local plugin agent |

Command lists and flags: [`src/kraken_server/README.md`](src/kraken_server/README.md), [`src/kraken_hub/README.md`](src/kraken_hub/README.md), [`src/kraken_agent/README.md`](src/kraken_agent/README.md). Config templates: [`config/templates`](config/templates/README.md).

If you see `No module named kraken_hub`, the global/system Python is being used. Use `uv run python -m kraken_hub` from the repo root, or select the project `.venv` as above.

## Build

Each plugin owns its build scripts:

```powershell
.\plugins\contour\scripts\build_windows.ps1
```

```bash
./plugins/contour/scripts/build_linux.sh
```

## Work planning and verification

Hub: open a project and choose **?????????? ? ???? ???????????????** (English: restoration work plan).
Plans retain scoped tasks, assignments, dependencies, progress, acceptance evidence and baselines
in the existing event store. Persistent servers expose `/api/v1/projects/{project_id}/work-plans`;
updates require `If-Match` and `Idempotency-Key`. See the
[requirements matrix and verification limits](docs/audits/2026-10-23-production-readiness.md).

To run test modules in separate processes and retain logs, JUnit XML and JSON results:

```powershell
.venv/Scripts/python.exe tools/verify_repository.py tests --jobs 2 --report .test_runtime/verification
```
