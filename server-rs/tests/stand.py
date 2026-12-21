"""Black-box acceptance for the Rust project server. Starts a disposable PostgreSQL cluster."""

import hashlib
import io
import os
import secrets
import socket
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import httpx
import psutil
import psycopg
from PIL import Image

from kraken_hub.application.principal_payload import _principal_from_server_payload
from kraken_hub.infrastructure.remote.client import RemoteAuth, RemoteHttpClient, RemoteServerProjectService
from kraken_manager.domain.project import GridOrientation, LayerType

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "target" / os.getenv("KRAKEN_RS_PROFILE", "debug")
SERVER = BIN / ("kraken-server.exe" if os.name == "nt" else "kraken-server")
PG = Path(os.environ.get("PG_BIN", r"C:\Program Files\PostgreSQL\18\bin"))
PASS = secrets.token_urlsafe(20)


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def cluster(base):
    pg = base / "postgres"
    pwd = base / "password"
    pwd.write_text(secrets.token_urlsafe(30), encoding="ascii")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PG", "KRAKEN_"))}
    env.update(
        PGHOST="127.0.0.1",
        PGPORT=str(port()),
        PGUSER="stand",
        PGPASSWORD=pwd.read_text(),
        PG_BIN=str(PG),
        KRAKEN_RS_ROOT=str(base / "storage"),
    )

    def run(tool, *args):
        subprocess.run([PG / tool, *args], env=env, check=True, stdout=subprocess.DEVNULL, timeout=90)

    run("initdb", "-D", pg, "-U", "stand", "--auth=scram-sha-256", "--pwfile", pwd, "--encoding=UTF8", "--no-locale")
    pwd.unlink()
    run("pg_ctl", "-D", pg, "-l", base / "pg.log", "-o", f"-h 127.0.0.1 -p {env['PGPORT']}", "-w", "start")
    try:
        yield env
    finally:
        run("pg_ctl", "-D", pg, "-m", "fast", "-w", "stop")


@contextmanager
def serve(env):
    address = f"http://127.0.0.1:{port()}"
    with subprocess.Popen([SERVER, "serve", "--port", address.split(":")[-1]], env=env, stdin=subprocess.PIPE) as p:
        try:
            with httpx.Client(base_url=address, trust_env=False, timeout=30) as c:
                for _ in range(100):
                    if p.poll() is not None:
                        raise RuntimeError(p.returncode)
                    try:
                        if c.get("/api/v1/health").json()["status"] == "ok":
                            break
                    except httpx.ConnectError:
                        time.sleep(0.05)
                else:
                    raise TimeoutError("server did not start")
                yield c, address, p.pid
        finally:
            if p.poll() is None:
                p.stdin.write(b"stop\n")
                p.stdin.flush()
                try:
                    p.wait(12)
                except subprocess.TimeoutExpired:
                    p.kill()
                    raise
            assert p.returncode == 0


def login(c, url):
    def sign_in(password):
        return c.post("/api/v1/auth/sessions", json={"username": "admin", "password": password})

    assert sign_in("wrong").status_code == 401
    access = sign_in(PASS).json()["access_token"]
    c.headers["Authorization"] = "Bearer " + access
    principal = _principal_from_server_payload(c.get("/api/v1/session").json())
    return RemoteServerProjectService(
        url,
        auth=RemoteAuth(access, principal),
        data_dir=Path(tempfile.gettempdir()) / str(uuid4()),
        http=RemoteHttpClient(url),
    )


def catalog(c, client):
    assert len(client.list_projects()) == 0

    def create(name, key):
        return client.create_project(
            principal=client.auth.principal,
            name=name,
            width=16,
            height=8,
            orientation=GridOrientation.Y_DOWN,
            idempotency_key=key,
        )

    a = create("Кристалл A", "first")
    assert create("Кристалл A", "first") == a
    conflict = c.post(
        "/api/v1/projects",
        headers={"Idempotency-Key": "first"},
        json={"name": "different", "width": 16, "height": 8, "orientation": "y_down"},
    )
    assert conflict.status_code == 409, conflict.text
    b = create("Проект Б", "second")
    assert {p.id for p in client.list_projects()} == {a.id, b.id}
    print("PASS Hub login, bootstrap, idempotency and two independent projects", flush=True)
    return a, b


def children(pid):
    return [p for p in psutil.Process(pid).children() if p.name().startswith("kraken-server")]


def child(pid, project):
    (found,) = [p for p in children(pid) if str(project.id) in p.cmdline()]
    return found


def image(n):
    data = io.BytesIO()
    Image.new("L", (64, 64), n).save(data, "PNG")
    return data.getvalue()


def frame(project, layer):
    return f"/api/v2/projects/{project.id}/frames/{layer.id}/1/1"


def isolation(c, client, pid, a, b, env):
    assert not children(pid)
    assert c.get(f"/api/v1/projects/{uuid4()}").status_code == 404
    with ThreadPoolExecutor(20) as pool:
        results = list(pool.map(lambda _: c.get(f"/api/v1/projects/{a.id}"), range(20)))
    assert all(r.status_code == 200 and r.json()["name"] == a.name for r in results)
    assert len(children(pid)) == 1
    assert client.get_project(b.id) == b
    pa, pb = child(pid, a), child(pid, b)
    assert len(children(pid)) == 2 and pa.pid != pb.pid
    assert "PGPASSWORD" not in pa.environ()
    assert "PGPASSWORD" not in pb.environ()

    def layer(project):
        return client.create_layer(
            principal=client.auth.principal,
            project=project,
            name="Metal",
            layer_type=LayerType.METAL,
            order=1,
            idempotency_key="metal",
        )

    la, lb = layer(a), layer(b)
    assert client.list_layers(a.id) == (la,)
    assert (
        c.put(frame(a, lb), content=image(10), headers={"Idempotency-Key": "wrong", "If-Match": "1"}).status_code == 404
    )
    for project, live, n in ((a, la, 17), (b, lb, 42)):
        with psycopg.connect(
            host=env["PGHOST"],
            port=env["PGPORT"],
            user=env["PGUSER"],
            password=env["PGPASSWORD"],
            dbname="krp_" + str(project.id).replace("-", "") + "_g1",
        ) as db:
            assert str(db.execute("SELECT project_id FROM identity").fetchone()[0]) == str(project.id)
            database = db.execute("SELECT current_database()").fetchone()[0]
            other = "krp_" + str(b.id if project == a else a.id).replace("-", "") + "_g1"
            assert db.execute("SELECT has_database_privilege(%s,%s,'CONNECT')", (database, database)).fetchone() == (
                True,
            )
            for denied in (other, "kraken_system"):
                assert db.execute("SELECT has_database_privilege(%s,%s,'CONNECT')", (database, denied)).fetchone() == (
                    False,
                )
        reply = c.put(
            frame(project, live), content=image(n), headers={"Idempotency-Key": "first-frame", "If-Match": "1"}
        )
        assert reply.status_code == 200, reply.text
        assert c.get(frame(project, live)).content == image(n)

    def read_matrix(project, live, n):
        viewport = client.matrix_viewport(project.id, layer_id=live.id, x1=1, y1=1, x2=2, y2=2)
        assert viewport["cells"][0]["sha256"] == hashlib.sha256(image(n)).hexdigest()

    with ThreadPoolExecutor(2) as pool:
        reads = [pool.submit(read_matrix, *args) for args in ((a, la, 17), (b, lb, 42))]
        for read in reads:
            read.result()
    pa.kill()
    pa.wait(8)
    assert c.get(frame(b, lb)).content == image(42)
    assert child(pid, b).pid == pb.pid
    assert c.get(frame(a, la)).content == image(17)
    assert child(pid, a).pid != pa.pid
    replay = c.put(frame(a, la), content=image(17), headers={"Idempotency-Key": "first-frame", "If-Match": "1"})
    assert replay.json()["revision"] == 2
    assert client.get_project(a.id).revision == 2
    assert (
        c.put(frame(a, la), content=image(3), headers={"Idempotency-Key": "stale", "If-Match": "1"}).status_code == 409
    )
    print(
        "PASS concurrent opens, matrix, per-project database, kill/restart and replay",
        pa.pid,
        child(pid, a).pid,
        pb.pid,
        flush=True,
    )
    return la, lb


def recovery(c, client, pid, a, b, la, lb, env):
    base = f"/api/v2/projects/{a.id}"
    old = {"X-Kraken-Project-Generation": "1"}
    bad, good = str(uuid4()), str(uuid4())
    for sid in [bad, good]:
        result = c.put(f"{base}/snapshots/{sid}", headers=old)
        assert result.status_code == 201, result.text
    root = Path(env["KRAKEN_RS_ROOT"])
    corrupt = root / "snapshots" / bad / "blobs" / hashlib.sha256(image(17)).hexdigest()
    corrupt.write_bytes(image(99))
    now = client.get_project(a.id)
    renamed = client.rename_project(
        principal=client.auth.principal, project=now, name="После снимка", idempotency_key="rename"
    )
    assert renamed.revision == 3
    after = c.put(frame(a, la), content=image(66), headers={**old, "If-Match": "3", "Idempotency-Key": "next"})
    assert after.status_code == 200, after.text
    assert c.post(f"{base}/restore/{bad}", headers=old).status_code == 409
    assert c.get(frame(a, la)).content == image(66)
    assert c.get(base + "/context").json()["generation"] == 1
    assert c.post(f"/api/v2/projects/{b.id}/restore/{good}", headers=old).status_code == 404
    b_pid = child(pid, b).pid
    with ThreadPoolExecutor(1) as pool:
        restoring = pool.submit(c.post, f"{base}/restore/{good}", headers=old)
        writes = []
        while not restoring.done() and len(writes) < 100:
            n = len(writes)
            out = c.put(
                frame(b, lb), content=image(100 + n), headers={"If-Match": str(2 + n), "Idempotency-Key": f"live-{n}"}
            )
            assert out.status_code == 200, out.text
            writes.append(out.json()["revision"])
            time.sleep(0.02)
        restored = restoring.result()
    assert restored.status_code == 200, restored.text
    generation = restored.json()["generation"]
    assert generation > 1 and len(writes) >= 2 and child(pid, b).pid == b_pid
    assert c.get(frame(b, lb)).content == image(99 + len(writes))
    assert c.get(frame(a, la)).content == image(17)
    assert client.get_project(a.id) == next(p for p in client.list_projects() if p.id == a.id)
    assert client.get_project(a.id).name == a.name
    assert client.get_project(b.id).revision == writes[-1]
    with psycopg.connect(
        host=env["PGHOST"],
        port=env["PGPORT"],
        user=env["PGUSER"],
        password=env["PGPASSWORD"],
        dbname="krp_" + str(b.id).replace("-", "") + "_g1",
    ) as db:
        persisted = [
            r[0]
            for r in db.execute(
                "SELECT (reply->>'revision')::int FROM commands WHERE request_key LIKE 'live-%' ORDER BY 1"
            )
        ]
        assert writes == persisted
    h = {"Idempotency-Key": "stale-after-restore", "If-Match": "2"}
    for extra in [old, {}]:
        stale = c.put(frame(a, la), content=image(200), headers={**h, **extra})
        assert stale.status_code == 409, stale.text
    assert c.post(f"{base}/restore/{good}", headers=old).status_code == 409
    assert c.get(frame(a, la)).content == image(17)
    fresh = c.put(frame(a, la), content=image(23), headers={**h, "X-Kraken-Project-Generation": str(generation)})
    assert fresh.status_code == 200, fresh.text
    print(
        "PASS restore, rejected corrupt snapshot and stale writes, generation",
        generation,
        "B commits",
        len(writes),
        flush=True,
    )
    return generation


def wait_for_lock(db, db_name):
    until = time.monotonic() + 7
    while time.monotonic() < until:
        db.execute("SELECT pg_stat_clear_snapshot()")
        if db.execute(
            "SELECT 1 FROM pg_stat_activity WHERE usename=%s AND wait_event_type='Lock'", (db_name,)
        ).fetchone():
            return
        time.sleep(0.03)
    raise TimeoutError("worker did not reach SQL barrier")


def interrupt_write(c, client, pid, a, b, la, generation, env):
    """Hold a row, observe the worker actually blocked in SQL, then kill just that worker."""
    db_name = f"krp_{str(a.id).replace('-', '')}_g{generation}"
    headers = {"Idempotency-Key": "interrupted", "If-Match": "3", "X-Kraken-Project-Generation": str(generation)}
    with ThreadPoolExecutor(1) as pool:
        with psycopg.connect(
            host=env["PGHOST"], port=env["PGPORT"], user=env["PGUSER"], password=env["PGPASSWORD"], dbname=db_name
        ) as db:
            db.execute("SELECT * FROM project FOR UPDATE")
            pending = pool.submit(c.put, frame(a, la), content=image(98), headers=headers)
            wait_for_lock(db, db_name)
            pb = child(pid, b)
            prior = client.get_project(b.id)
            changed = client.rename_project(
                principal=client.auth.principal,
                project=prior,
                name="Б продолжает работу",
                idempotency_key="during-crash",
            )
            assert changed.revision == prior.revision + 1
            # A blocked project must not block the department catalog.
            summaries = c.get("/api/v1/projects", timeout=2).json()["items"]
            by_id = {item["project_id"]: item for item in summaries}
            assert by_id[str(a.id)]["summary_pending"] is True
            assert by_id[str(b.id)]["name"] == changed.name
            proc = child(pid, a)
            proc.kill()
            proc.wait(8)
            assert pending.result().status_code == 503
        assert c.get(frame(a, la)).content == image(23)
        for _ in range(2):
            response = c.put(frame(a, la), content=image(98), headers=headers)
            assert response.status_code == 200 and response.json()["revision"] == 4, response.text
        assert child(pid, b).pid == pb.pid and client.get_project(b.id) == changed
        assert c.get(frame(a, la)).content == image(98)
        assert all(not item.get("summary_pending") for item in c.get("/api/v1/projects").json()["items"])
    print("PASS killed writer inside transaction, B advanced, retry committed once", flush=True)


def lost_ack(c, client, pid, a, la, generation, env):
    """Delay the catalog ack until after the project has committed and the HTTP client has left."""
    name = f"krp_{str(a.id).replace('-', '')}_g{generation}"
    conn = dict(host=env["PGHOST"], port=env["PGPORT"], user=env["PGUSER"], password=env["PGPASSWORD"])
    headers = {"Idempotency-Key": "lost-ack", "If-Match": "4", "X-Kraken-Project-Generation": str(generation)}
    with ThreadPoolExecutor(1) as pool, psycopg.connect(**conn, dbname="kraken_system") as catalog_db:
        with psycopg.connect(**conn, dbname=name) as project_db:
            project_db.execute("SELECT * FROM project FOR UPDATE")
            pending = pool.submit(c.put, frame(a, la), content=image(84), headers=headers, timeout=2)
            wait_for_lock(project_db, name)
            catalog_db.execute("SELECT id FROM projects WHERE id=%s FOR UPDATE", (str(a.id),))
            project_db.commit()
            try:
                pending.result()
            except httpx.ReadTimeout:
                (receipt,) = project_db.execute("SELECT reply FROM commands WHERE request_key='lost-ack'").fetchall()
                assert receipt[0]["revision"] == 5
            else:
                raise AssertionError("HTTP response was not held by the catalog barrier")
            proc = child(pid, a)
            proc.kill()
            proc.wait(8)
    retry = c.put(frame(a, la), content=image(84), headers=headers)
    assert retry.status_code == 200 and retry.json() == receipt[0], retry.text
    assert c.put(frame(a, la), content=image(85), headers=headers).status_code == 409
    assert client.get_project(a.id).revision == 5 and c.get(frame(a, la)).content == image(84)
    print("PASS lost HTTP ack after database commit, new worker returned original receipt", flush=True)


def interrupted_create(c, env, payload):
    # Inject a failure in the very last step, after the role, DB and files exist.
    with psycopg.connect(
        host=env["PGHOST"],
        port=env["PGPORT"],
        user=env["PGUSER"],
        password=env["PGPASSWORD"],
        dbname="kraken_system",
        autocommit=True,
    ) as db:
        db.execute("""
            CREATE FUNCTION reject_publish() RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN RAISE EXCEPTION 'publication barrier'; END $$;
            CREATE TRIGGER fail_publish BEFORE UPDATE ON projects
            FOR EACH ROW WHEN (NEW.ready AND NOT OLD.ready) EXECUTE FUNCTION reject_publish()
        """)
        assert c.post("/api/v1/projects", **payload).status_code == 503
        db.execute("DROP TRIGGER fail_publish ON projects")
        project, generation = db.execute("SELECT id,generation FROM projects WHERE NOT ready").fetchone()
        assert generation == 1
        assert len(c.get("/api/v1/projects").json()["items"]) == 2
        return str(project)


def resume_create(c, payload, project):
    conflict = {**payload, "json": {**payload["json"], "name": "other"}}
    assert c.post("/api/v1/projects", **conflict).status_code == 409
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: c.post("/api/v1/projects", **payload), range(4)))
    for result in results:
        assert result.status_code == 201, result.text
        assert result.json() == results[0].json() and result.json()["project_id"] == project
    assert len(c.get("/api/v1/projects").json()["items"]) == 3
    assert c.get(f"/api/v1/projects/{project}").json()["name"] == payload["json"]["name"]
    assert c.get(f"/api/v2/projects/{project}/context").json()["generation"] == 2
    updated = c.patch(
        f"/api/v1/projects/{project}",
        headers={"Idempotency-Key": "edit", "If-Match": "0", "X-Kraken-Project-Generation": "2"},
        json={"name": "После повтора"},
    )
    assert updated.status_code == 200 and updated.json()["revision"] == 1, updated.text
    print("PASS interrupted creation resumed after restart, original UUID, four identical responses", flush=True)


def main():
    assert __debug__ and SERVER.is_file(), f"Build the server first: {SERVER}"
    with tempfile.TemporaryDirectory() as directory, cluster(Path(directory)) as env:

        def init(password):
            return subprocess.run([SERVER, "init", "--username", "admin"], input=password.encode(), env=env, timeout=45)

        assert init(PASS).returncode == 0
        assert init("cannot-replace-admin").returncode != 0
        with serve(env) as (c, url, pid):
            assert c.get("/api/v1/projects").status_code == 401
            client = login(c, url)
            a, b = catalog(c, client)
            la, lb = isolation(c, client, pid, a, b, env)
            generation = recovery(c, client, pid, a, b, la, lb, env)
            interrupt_write(c, client, pid, a, b, la, generation, env)
        with serve(env) as (c, url, pid):
            client = login(c, url)
            assert len(client.list_projects()) == 2
            assert not children(pid)
            assert c.get(f"/api/v2/projects/{a.id}/context").json()["generation"] == generation
            assert c.get(frame(a, la)).content == image(98)
            lost_ack(c, client, pid, a, la, generation, env)
            payload = {"headers": {"Idempotency-Key": "publish"}, "json": {"name": "recovery", "width": 8, "height": 8}}
            pending = interrupted_create(c, env, payload)
        with serve(env) as (c, url, pid):
            login(c, url)
            resume_create(c, payload, pending)
            print("PASS cold restart with restored project and preserved registry", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Stand checks require Python assertions")
    main()
