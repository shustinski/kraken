"""Black-box acceptance for the Rust project server. Starts a disposable PostgreSQL cluster."""
import os
import secrets
import hashlib
import io
from concurrent.futures import ThreadPoolExecutor
import socket
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import httpx
import psycopg
import psutil
from PIL import Image
from kraken_hub.infrastructure.remote.client import RemoteAuth, RemoteHttpClient, RemoteServerProjectService
from kraken_hub.application.principal_payload import _principal_from_server_payload
from kraken_manager.domain.project import GridOrientation, LayerType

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
                yield c,address,p.pid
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


def children(pid):
    return [p for p in psutil.Process(pid).children() if p.name().startswith("kraken-server")]

def child(pid,project):
    found,=[p for p in children(pid) if str(project.id) in p.cmdline()]
    return found

def image(n):
    data=io.BytesIO()
    Image.new("L",(64,64),n).save(data,"PNG")
    return data.getvalue()

def frame(project,layer):
    return f"/api/v2/projects/{project.id}/frames/{layer.id}/1/1"

def isolation(c,client,pid,a,b,env):
    assert not children(pid)
    assert c.get(f"/api/v1/projects/{uuid4()}").status_code==404
    with ThreadPoolExecutor(20) as pool:
        results=list(pool.map(lambda _: c.get(f"/api/v1/projects/{a.id}"),range(20)))
    assert all(r.status_code==200 and r.json()["name"]==a.name for r in results)
    assert len(children(pid))==1
    assert client.get_project(b.id)==b
    pa,pb=child(pid,a),child(pid,b)
    assert len(children(pid))==2 and pa.pid!=pb.pid
    def layer(project):
        return client.create_layer(principal=client.auth.principal,project=project,name="Metal",layer_type=LayerType.METAL,order=1,idempotency_key="metal")
    la,lb=layer(a),layer(b)
    assert client.list_layers(a.id)==(la,)
    assert c.put(frame(a,lb),content=image(10),headers={"Idempotency-Key":"wrong","If-Match":"1"}).status_code==404
    for project,live,n in ((a,la,17),(b,lb,42)):
        with psycopg.connect(host=env["PGHOST"],port=env["PGPORT"],user=env["PGUSER"],password=env["PGPASSWORD"],
                             dbname="krp_"+str(project.id).replace("-","")+"_g1") as db:
            assert str(db.execute("SELECT project_id FROM identity").fetchone()[0])==str(project.id)
            assert db.execute("SELECT current_database()").fetchone()[0].startswith("krp_")
        reply=c.put(frame(project,live),content=image(n),headers={"Idempotency-Key":"first-frame","If-Match":"1"})
        assert reply.status_code==200,reply.text
        assert c.get(frame(project,live)).content==image(n)
        viewport=c.get(f"/api/v1/projects/{project.id}/viewport",params={"layer_id":live.id,"x1":1,"y1":1,"x2":2,"y2":2})
        assert viewport.json()["cells"][0]["sha256"]==hashlib.sha256(image(n)).hexdigest()
    pa.kill()
    pa.wait(8)
    assert c.get(frame(b,lb)).content==image(42)
    assert child(pid,b).pid==pb.pid
    assert c.get(frame(a,la)).content==image(17)
    assert child(pid,a).pid!=pa.pid
    replay=c.put(frame(a,la),content=image(17),headers={"Idempotency-Key":"first-frame","If-Match":"1"})
    assert replay.json()["revision"]==2
    assert client.get_project(a.id).revision==2
    assert c.put(frame(a,la),content=image(3),headers={"Idempotency-Key":"stale","If-Match":"1"}).status_code==409
    print("PASS concurrent opens, matrix, per-project database, kill/restart and replay",pa.pid,child(pid,a).pid,pb.pid,flush=True)
    return la,lb

def main():
    assert __debug__ and SERVER.is_file(), f"Build the server first: {SERVER}"
    with tempfile.TemporaryDirectory() as directory,cluster(Path(directory)) as env:
        def init(password):
            return subprocess.run([SERVER,"init","--username","admin"],input=password.encode(),env=env,timeout=45)
        assert init(PASS).returncode==0
        assert init("cannot-replace-admin").returncode!=0
        with serve(env) as (c,url,pid):
            assert c.get("/api/v1/projects").status_code==401
            client=login(c,url)
            a,b=catalog(c,client)
            la,lb=isolation(c,client,pid,a,b,env)


if __name__=="__main__": main()
