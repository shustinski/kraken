"""Black-box acceptance for the Rust project server. Starts a disposable PostgreSQL cluster."""
import os
import secrets
import shutil
import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import httpx
import psycopg
from kraken_hub.infrastructure.remote.client import RemoteAuth, RemoteHttpClient, RemoteServerProjectService
from kraken_hub.application.principal_payload import _principal_from_server_payload
from kraken_manager.domain.project import GridOrientation

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "target" / os.getenv("KRAKEN_RS_PROFILE", "debug")
SERVER = BIN / ("kraken-server.exe" if os.name == "nt" else "kraken-server")
PG = Path(os.environ.get("PG_BIN", r"C:\Program Files\PostgreSQL\18\bin"))
PASS = secrets.token_urlsafe(20)


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        return s.getsockname()[1]


@contextmanager
def cluster(base):
    pg = base/"postgres"
    pwd = base/"password"
    pwd.write_text(secrets.token_urlsafe(30), encoding="ascii")
    env = {k:v for k,v in os.environ.items() if not k.startswith(("PG","KRAKEN_"))}
    env.update(PGHOST="127.0.0.1", PGPORT=str(port()), PGUSER="stand",PGPASSWORD=pwd.read_text(),
               PG_BIN=str(PG),KRAKEN_RS_ROOT=str(base/"storage"))
    def run(tool,*args):
        subprocess.run([PG/tool,*args],env=env,check=True,stdout=subprocess.DEVNULL,timeout=90)
    run("initdb","-D",pg,"-U","stand","--auth=scram-sha-256","--pwfile",pwd,"--encoding=UTF8","--no-locale")
    pwd.unlink()
    run("pg_ctl","-D",pg,"-l",base/"pg.log","-o",f"-h 127.0.0.1 -p {env['PGPORT']}","-w","start")
    try:
        yield env
    finally:
        run("pg_ctl","-D",pg,"-m","fast","-w","stop")


@contextmanager
def serve(env):
    address=f"http://127.0.0.1:{port()}"
    with subprocess.Popen([SERVER,"serve","--port",address.split(":")[-1]],env=env,stdin=subprocess.PIPE) as p:
        try:
            with httpx.Client(base_url=address,trust_env=False,timeout=30) as c:
                for _ in range(100):
                    if p.poll() is not None:raise RuntimeError(p.returncode)
                    try:
                        if c.get("/api/v1/health").json()["status"]=="ok":break
                    except httpx.ConnectError:
                        time.sleep(.05)
                else:raise TimeoutError("server did not start")
                yield c,address
        finally:
            if p.poll() is None:
                p.stdin.write(b"stop\n")
                p.stdin.flush()
                try:p.wait(12)
                except subprocess.TimeoutExpired:
                    p.kill()
                    raise
            assert p.returncode == 0


def login(c,url):
    def sign_in(password):
        return c.post("/api/v1/auth/sessions",json={"username":"admin","password":password})
    assert sign_in("wrong").status_code==401
    access=sign_in(PASS).json()["access_token"]
    c.headers["Authorization"]="Bearer "+access
    principal=_principal_from_server_payload(c.get("/api/v1/session").json())
    return RemoteServerProjectService(url,auth=RemoteAuth(access,principal),
        data_dir=Path(tempfile.gettempdir())/str(uuid4()),http=RemoteHttpClient(url))


def catalog(c,client):
    assert len(client.list_projects()) == 0
    def create(name,key):
        return client.create_project(principal=client.auth.principal,name=name,width=16,height=8,
            orientation=GridOrientation.Y_DOWN,idempotency_key=key)
    a=create("Кристалл A","first")
    assert create("Кристалл A","first")==a
    conflict=c.post("/api/v1/projects",headers={"Idempotency-Key":"first"},json={
        "name":"different","width":16,"height":8,"orientation":"y_down"})
    assert conflict.status_code==409,conflict.text
    b=create("Проект Б","second")
    assert {p.id for p in client.list_projects()}=={a.id,b.id}
    print("PASS Hub login, bootstrap, idempotency and two independent projects",flush=True)
    return a,b


def main():
    assert __debug__ and SERVER.is_file(), f"Build the server first: {SERVER}"
    with tempfile.TemporaryDirectory() as directory,cluster(Path(directory)) as env:
        def init(password):
            return subprocess.run([SERVER,"init","--username","admin"],input=password.encode(),env=env,timeout=45)
        assert init(PASS).returncode==0
        assert init("cannot-replace-admin").returncode!=0
        with serve(env) as (c,url):
            assert c.get("/api/v1/projects").status_code==401
            client=login(c,url)
            a,b=catalog(c,client)


if __name__=="__main__": main()
