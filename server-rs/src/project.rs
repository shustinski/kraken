//! Single-project worker. No HTTP listener or controller credentials.
use crate::db;
use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use tokio::{
    fs,
    io::{self, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt},
};
use tokio_postgres::Client;
use uuid::Uuid;

#[derive(Serialize, Deserialize)]
pub struct Boot {
    pub port: u16,
    pub installation: Uuid,
    pub generation: i64,
    pub directory: PathBuf,
    pub password: String,
}
#[derive(Serialize, Deserialize)]
pub enum Read {
    Project,
    Layers,
    Frame(Uuid, i32, i32),
    Viewport(Bounds),
}
#[derive(Serialize, Deserialize)]
pub struct Bounds {
    pub layer_id: Uuid,
    pub x1: i32,
    pub y1: i32,
    pub x2: i32,
    pub y2: i32,
    #[serde(default)]
    pub lod: i32,
}
#[derive(Serialize, Deserialize)]
pub enum Change {
    Rename(String),
    Layer(Layer),
    Frame {
        layer: Uuid,
        x: i32,
        y: i32,
        data: String,
    },
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    pub name: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub order: i32,
    pub layer_id: Option<Uuid>,
}

#[derive(Serialize, Deserialize)]
pub enum Request {
    Read(Read),
    Write {
        key: String,
        revision: i64,
        change: Change,
    },
}
#[derive(Serialize, Deserialize)]
pub struct Reply {
    pub status: u16,
    pub body: Value,
    pub summary: Value,
}

const LIMIT: usize = 8 * 1024 * 1024;
pub async fn send<W: AsyncWrite + Unpin, T: Serialize>(pipe: &mut W, data: &T) -> Result<()> {
    let bytes = serde_json::to_vec(data)?;
    ensure!(bytes.len() <= LIMIT, "IPC response too large");
    pipe.write_u32(bytes.len() as u32).await?;
    pipe.write_all(&bytes).await?;
    pipe.flush().await?;
    Ok(())
}
pub async fn receive<R: AsyncRead + Unpin, T: DeserializeOwned>(pipe: &mut R) -> Result<T> {
    let n = pipe.read_u32().await? as usize;
    ensure!(n <= LIMIT, "IPC message too large");
    let mut buf = vec![0; n];
    pipe.read_exact(&mut buf).await?;
    Ok(serde_json::from_slice(&buf)?)
}
pub fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
pub async fn read_blob(root: &Path, hash: &str) -> Result<Vec<u8>> {
    ensure!(
        hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid digest"
    );
    let bytes = fs::read(root.join("blobs").join(hash)).await?;
    ensure!(digest(&bytes) == hash, "frame integrity error");
    Ok(bytes)
}
async fn store_blob(root: &Path, bytes: &[u8], hash: &str) -> Result<()> {
    let dir = root.join("blobs");
    let target = dir.join(hash);
    if fs::try_exists(&target).await? {
        read_blob(root, hash).await?;
        return Ok(());
    }
    let tmp = dir.join(format!(".{}.tmp", Uuid::new_v4()));
    let mut f = fs::File::create_new(&tmp).await?;
    f.write_all(bytes).await?;
    f.sync_all().await?;
    drop(f);
    fs::rename(tmp, target).await?;
    Ok(())
}
pub async fn run(id: Uuid) -> Result<()> {
    let mut input = io::stdin();
    let mut output = io::stdout();
    let boot: Boot = receive(&mut input).await?;
    let name = db::name(id, boot.generation);
    let mut client = db::connect(boot.port, &name, &name, &boot.password).await?;
    let row=client.query_one("SELECT pg_try_advisory_lock(81734) FROM identity WHERE project_id=$1 AND generation=$2 AND installation=$3",
        &[&id,&boot.generation,&boot.installation]).await?;
    ensure!(row.get::<_, bool>(0), "project already has a writer");
    send(&mut output, &id).await?;
    loop {
        let request: Request = match receive(&mut input).await {
            Ok(msg) => msg,
            Err(e)
                if e.downcast_ref::<io::Error>()
                    .is_some_and(|e| e.kind() == io::ErrorKind::UnexpectedEof) =>
            {
                return Ok(());
            }
            Err(e) => return Err(e),
        };
        let response = execute(&mut client, &boot, id, request).await?;
        send(&mut output, &response).await?;
    }
}

fn inside(doc: &Value, x: i32, y: i32) -> bool {
    x > 0
        && y > 0
        && (x as i64) <= doc["width"].as_i64().unwrap_or(0)
        && (y as i64) <= doc["height"].as_i64().unwrap_or(0)
}
async fn execute(client: &mut Client, boot: &Boot, id: Uuid, request: Request) -> Result<Reply> {
    let mut doc: Value = client
        .query_one("SELECT summary FROM project", &[])
        .await?
        .get(0);
    let error = |status, code| Reply {
        status,
        body: Value::String(code),
        summary: doc.clone(),
    };
    let (key, revision, change) = match request {
        Request::Read(op) => {
            let body = match op {
                Read::Project => doc.clone(),
                Read::Layers => {
                    let layers = client
                        .query(
                            "SELECT doc FROM layers ORDER BY (doc->>'order')::integer,id",
                            &[],
                        )
                        .await?;
                    json!({"items":layers.iter().map(|r|r.get::<_,Value>(0)).collect::<Vec<_>>()})
                }
                Read::Frame(layer, x, y) => {
                    let Some(row) = client
                        .query_opt(
                            "SELECT sha256 FROM frames WHERE layer_id=$1 AND x=$2 AND y=$3",
                            &[&layer, &x, &y],
                        )
                        .await?
                    else {
                        return Ok(error(404, "frame.missing".into()));
                    };
                    let bytes = read_blob(&boot.directory, row.get(0)).await?;
                    Value::String(STANDARD.encode(bytes))
                }
                Read::Viewport(b) => {
                    if b.lod != 0
                        || b.x1 > b.x2
                        || b.y1 > b.y2
                        || !inside(&doc, b.x1, b.y1)
                        || !inside(&doc, b.x2, b.y2)
                        || i64::from(b.x2 - b.x1 + 1) * i64::from(b.y2 - b.y1 + 1) > 4096
                    {
                        return Ok(error(400, "viewport.invalid".into()));
                    }
                    if client
                        .query_opt("SELECT 1 FROM layers WHERE id=$1", &[&b.layer_id])
                        .await?
                        .is_none()
                    {
                        return Ok(error(404, "layer.missing".into()));
                    }
                    let rows=client.query("SELECT x,y,sha256 FROM frames WHERE layer_id=$1 AND x BETWEEN $2 AND $3 AND y BETWEEN $4 AND $5 ORDER BY y,x",
                        &[&b.layer_id,&b.x1,&b.x2,&b.y1,&b.y2]).await?;
                    let cells=rows.iter().map(|r|{
                        let x:i32=r.get(0);let y:i32=r.get(1);
                        let frame=Uuid::new_v5(&id,format!("frame:{x}:{y}").as_bytes());
                        json!({"frame_id":frame,"x":x,"y":y,"sha256":r.get::<_,String>(2),"status":"ready"})
                    }).collect::<Vec<_>>();
                    json!({"project_id":id,"layer_id":b.layer_id,"bounds":{"x1":b.x1,"y1":b.y1,"x2":b.x2,"y2":b.y2},
                        "revision":doc["revision"].to_string(),"lod":0,"cells":cells,"aggregates":[]})
                }
            };
            return Ok(Reply {
                status: 200,
                body,
                summary: doc,
            });
        }
        Request::Write {
            key,
            revision,
            change,
        } => (key, revision, change),
    };
    let fingerprint = json!({"revision":revision,"change":digest(&serde_json::to_vec(&change)?)});
    if let Some(row) = client
        .query_opt(
            "SELECT request_body,reply FROM commands WHERE generation=$1 AND request_key=$2",
            &[&boot.generation, &key],
        )
        .await?
    {
        if row.get::<_, Value>(0) != fingerprint {
            return Ok(error(409, "idempotency.conflict".into()));
        }
        return Ok(Reply {
            status: 200,
            body: row.get(1),
            summary: doc,
        });
    }
    if doc["revision"] != revision {
        return Ok(error(409, "revision.conflict".into()));
    }
    let next = revision.checked_add(1).context("revision overflow")?;
    let mut new_doc = doc.clone();
    new_doc["revision"] = json!(next);
    let tx = client.transaction().await?;
    let body = match change {
        Change::Rename(name) => {
            if name.trim().is_empty() || name.len() > 512 {
                return Ok(error(400, "name.invalid".into()));
            }
            new_doc["name"] = json!(name);
            new_doc.clone()
        }
        Change::Layer(layer) => {
            if layer.name.trim().is_empty()
                || layer.name.len() > 512
                || !matches!(
                    layer.kind.as_str(),
                    "metal" | "contact" | "gate" | "diffusion"
                )
            {
                return Ok(error(400, "layer.invalid".into()));
            }
            let lid = layer.layer_id.unwrap_or_else(Uuid::new_v4);
            let time: Value = tx.query_one("SELECT to_jsonb(now())", &[]).await?.get(0);
            let response = json!({"project_id":id,"layer_id":lid,"name":layer.name,"order":layer.order,"type":layer.kind,
                "revision":0,"state":"active","created_at":time});
            if tx
                .execute(
                    "INSERT INTO layers VALUES($1,$2) ON CONFLICT DO NOTHING",
                    &[&lid, &response],
                )
                .await?
                == 0
            {
                return Ok(error(409, "layer.exists".into()));
            }
            response
        }
        Change::Frame { layer, x, y, data } => {
            if !inside(&doc, x, y) {
                return Ok(error(400, "frame.outside".into()));
            }
            if tx
                .query_opt("SELECT 1 FROM layers WHERE id=$1", &[&layer])
                .await?
                .is_none()
            {
                return Ok(error(404, "layer.missing".into()));
            }
            let bytes = STANDARD.decode(data)?;
            let hash = digest(&bytes);
            store_blob(&boot.directory, &bytes, &hash).await?;
            tx.execute(
                "INSERT INTO frames VALUES ($1,$2,$3,$4,$5) ON CONFLICT(layer_id,x,y) DO UPDATE
                SET sha256=excluded.sha256,revision=excluded.revision",
                &[&layer, &x, &y, &hash, &next],
            )
            .await?;
            json!({"revision":next,"sha256":hash})
        }
    };
    doc = new_doc;
    let changed = tx
        .execute(
            "UPDATE project SET summary=$1 WHERE (summary->>'revision')::bigint=$2",
            &[&doc, &revision],
        )
        .await?;
    ensure!(changed == 1, "concurrent write");
    tx.execute(
        "INSERT INTO commands VALUES($1,$2,$3,$4)",
        &[&boot.generation, &key, &fingerprint, &body],
    )
    .await?;
    tx.commit().await?;
    Ok(Reply {
        status: 200,
        body,
        summary: doc,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn bounded_protocol() {
        let mut data = Vec::new();
        send(&mut data, &Read::Project).await.unwrap();
        let msg: Read = receive(&mut &data[..]).await.unwrap();
        assert!(matches!(msg, Read::Project));
        let too_long = (LIMIT as u32 + 1).to_be_bytes();
        let result = receive::<_, Value>(&mut &too_long[..]).await;
        assert!(result.unwrap_err().to_string().contains("too large"));
        assert!(
            receive::<_, Value>(&mut &data[..data.len() - 1])
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn blob_paths_are_not_client_paths() {
        let root = Path::new(".");
        for value in ["../test", "", &"X".repeat(64)] {
            assert_eq!(
                read_blob(root, value).await.unwrap_err().to_string(),
                "invalid digest"
            );
        }
    }

    #[test]
    fn one_based_geometry() {
        let d = json!({"width":2,"height":3});
        assert!(inside(&d, 1, 1) && inside(&d, 2, 3));
        for (x, y) in [(0, 1), (1, 0), (2, 4), (3, 1)] {
            assert!(!inside(&d, x, y))
        }
    }
}
