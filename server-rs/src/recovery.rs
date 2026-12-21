//! Project backup and restore. The caller owns the project's exclusive slot.
//! A snapshot is visible only after the controller has recorded its manifest digest.
use crate::{
    db,
    project::{digest, read_blob},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    env,
    path::{Path, PathBuf},
    time::Duration,
};
use tokio::{fs, io::AsyncReadExt, process::Command, time::timeout};
use tokio_postgres::Client;
use uuid::Uuid;

#[derive(Serialize, Deserialize)]
pub struct Manifest {
    pub id: Uuid,
    pub project: Uuid,
    pub installation: Uuid,
    pub generation: i64,
    pub dump: String,
    pub blobs: Vec<String>,
    pub summary: Value,
}
fn directory(id: Uuid) -> Result<PathBuf> {
    Ok(db::root()?.join("snapshots").join(id.to_string()))
}
async fn hash_file(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path).await?;
    let mut buf = vec![0; 128 * 1024];
    let mut hash = Sha256::new();
    loop {
        let n = file.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    Ok(format!("{:x}", hash.finalize()))
}

async fn pg(tool: &str, name: &str, path: &Path) -> Result<()> {
    let bin = PathBuf::from(env::var("PG_BIN")?);
    ensure!(bin.is_absolute(), "PG_BIN must be absolute");
    let mut process = Command::new(bin.join(format!("{tool}{}", env::consts::EXE_SUFFIX)));
    process.env_clear().kill_on_drop(true);
    for key in [
        "PGUSER",
        "PGPASSWORD",
        "PGHOST",
        "PGPORT",
        "SystemRoot",
        "TEMP",
        "TMP",
        "PATH",
        "LANG",
    ] {
        if let Some(value) = env::var_os(key) {
            process.env(key, value);
        }
    }
    process.args([
        "--no-password",
        "--no-owner",
        "--no-privileges",
        "--dbname",
        name,
    ]);
    if tool == "pg_dump" {
        process.args(["--format=custom", "--file"]).arg(path);
    } else {
        process
            .args(["--exit-on-error", "--single-transaction"])
            .arg(path);
    }
    let output = timeout(Duration::from_secs(120), process.output()).await??;
    ensure!(
        output.status.success(),
        "{tool} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(())
}
async fn blobs(db: &Client) -> Result<Vec<String>> {
    Ok(db
        .query("SELECT DISTINCT sha256 FROM frames ORDER BY sha256", &[])
        .await?
        .iter()
        .map(|row| row.get(0))
        .collect())
}
async fn copy_blobs(from: &Path, to: &Path, hashes: &[String]) -> Result<()> {
    fs::create_dir(to.join("blobs")).await?;
    for hash in hashes {
        let bytes = read_blob(from, hash).await?;
        let target = to.join("blobs").join(hash);
        fs::write(&target, &bytes).await?;
        ensure!(
            hash_file(&target).await? == *hash,
            "copied frame digest mismatch"
        );
    }
    Ok(())
}
pub async fn snapshot(
    system: &Client,
    installation: Uuid,
    id: Uuid,
    g: i64,
    sid: Uuid,
) -> Result<()> {
    let target = directory(sid)?;
    fs::create_dir_all(target.parent().unwrap()).await?;
    fs::create_dir(&target)
        .await
        .context("snapshot name already in use")?;
    let name = db::name(id, g);
    let project = db::admin(&name).await?;
    project
        .query_one(
            "SELECT 1 FROM identity WHERE installation=$1 AND project_id=$2 AND generation=$3",
            &[&installation, &id, &g],
        )
        .await?;
    let summary = project
        .query_one("SELECT summary FROM project", &[])
        .await?
        .get(0);
    let dump = target.join("project.dump");
    pg("pg_dump", &name, &dump).await?;
    let blobs = blobs(&project).await?;
    copy_blobs(&db::directory(id, g)?, &target, &blobs).await?;
    let manifest = Manifest {
        id: sid,
        project: id,
        installation,
        generation: g,
        summary,
        blobs,
        dump: hash_file(&dump).await?,
    };
    let bytes = serde_json::to_vec(&manifest)?;
    fs::write(target.join("manifest.json"), &bytes).await?;
    system
        .execute(
            "INSERT INTO snapshots(id,project_id,generation,manifest_hash) VALUES($1,$2,$3,$4)",
            &[&sid, &id, &g, &digest(&bytes)],
        )
        .await?;
    Ok(())
}

pub async fn verify(sid: Uuid, id: Uuid, installation: Uuid, expected: &str) -> Result<Manifest> {
    let source = directory(sid)?;
    let bytes = fs::read(source.join("manifest.json")).await?;
    ensure!(digest(&bytes) == expected, "snapshot manifest mismatch");
    let manifest: Manifest = serde_json::from_slice(&bytes)?;
    ensure!(
        manifest.id == sid && manifest.project == id && manifest.installation == installation,
        "snapshot identity mismatch"
    );
    ensure!(
        hash_file(&source.join("project.dump")).await? == manifest.dump,
        "dump digest mismatch"
    );
    for hash in &manifest.blobs {
        read_blob(&source, hash).await?;
    }
    Ok(manifest)
}

pub async fn restore(system: &Client, old: i64, manifest: Manifest) -> Result<i64> {
    let id = manifest.project;
    // A failed restore must not reuse a partially populated generation.
    let next:i64=system.query_one("UPDATE projects SET next_generation=next_generation+1 WHERE id=$1 AND generation=$2 RETURNING next_generation-1",&[&id,&old]).await?.get(0);
    let project = db::provision(system, manifest.installation, id, next, None).await?;
    let target = db::directory(id, next)?;
    let source = directory(manifest.id)?;
    copy_blobs(&source, &target, &manifest.blobs).await?;
    let name = db::name(id, next);
    let staged = target.join("restore.dump");
    fs::copy(source.join("project.dump"), &staged).await?;
    ensure!(
        hash_file(&staged).await? == manifest.dump,
        "dump changed during restore"
    );
    pg("pg_restore", &name, &staged).await?;
    fs::remove_file(staged).await?;
    let row=project.query_one("SELECT summary FROM project,identity WHERE installation=$1 AND project_id=$2 AND generation=$3",
        &[&manifest.installation,&id,&manifest.generation]).await?;
    let summary: Value = row.get(0);
    ensure!(
        summary == manifest.summary && summary["project_id"] == id.to_string(),
        "project metadata mismatch"
    );
    ensure!(
        blobs(&project).await? == manifest.blobs,
        "incomplete set of restored frames"
    );
    project
        .execute("UPDATE identity SET generation=$1", &[&next])
        .await?;
    db::grant(&project, &name).await?;
    let switched=system.execute("UPDATE projects SET generation=$1,summary=$2,dirty=false WHERE id=$3 AND generation=$4 AND ready",
        &[&next,&summary,&id,&old]).await?;
    ensure!(switched == 1, "generation changed during restore");
    Ok(next)
}
