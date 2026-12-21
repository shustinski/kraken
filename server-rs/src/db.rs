//! Provisioning is confined to the controller. Workers never receive the cluster credentials.
use anyhow::{Context, Result, ensure};
use argon2::{Argon2, PasswordHasher, password_hash::SaltString};
use serde_json::Value;
use std::{env, path::PathBuf, time::Duration};
use tokio::fs;
use tokio_postgres::{Client, Config, NoTls};
use uuid::Uuid;

pub const SYSTEM: &str = "kraken_system";

pub fn root() -> Result<PathBuf> {
    let dir = PathBuf::from(env::var("KRAKEN_RS_ROOT")?);
    ensure!(dir.is_absolute(), "KRAKEN_RS_ROOT must be absolute");
    Ok(dir)
}

pub fn port() -> Result<u16> {
    ensure!(
        env::var("PGHOST")? == "127.0.0.1",
        "test cluster must be local"
    );
    Ok(env::var("PGPORT")?.parse()?)
}

pub async fn connect(port: u16, database: &str, user: &str, secret: &str) -> Result<Client> {
    let (client, connection) = Config::new()
        .host("127.0.0.1")
        .port(port)
        .user(user)
        .password(secret)
        .dbname(database)
        .connect_timeout(Duration::from_secs(5))
        .connect(NoTls)
        .await
        .with_context(|| format!("connecting to {database}"))?;
    tokio::spawn(async move {
        if let Err(error) = connection.await {
            eprintln!("PostgreSQL connection lost: {error}");
        }
    });
    Ok(client)
}

pub async fn admin(database: &str) -> Result<Client> {
    connect(
        port()?,
        database,
        &env::var("PGUSER")?,
        &env::var("PGPASSWORD")?,
    )
    .await
}

pub fn random_secret() -> String {
    format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple())
}

pub async fn init(username: &str, password: &str) -> Result<()> {
    ensure!(
        !username.trim().is_empty() && username.chars().count() <= 100,
        "Invalid admin name"
    );
    ensure!(
        (12..=1024).contains(&password.len()),
        "Use a password between 12 and 1024 bytes"
    );
    let root = root()?;
    let cluster = admin("postgres").await?;
    ensure!(
        cluster
            .query_opt("SELECT 1 FROM pg_database WHERE datname=$1", &[&SYSTEM])
            .await?
            .is_none(),
        "kraken_system already exists, refusing initialization"
    );
    let salt = SaltString::encode_b64(Uuid::new_v4().as_bytes())
        .map_err(|_| anyhow::anyhow!("salt generation failed"))?;
    let hash = Argon2::default()
        .hash_password(password.as_bytes(), &salt)
        .map_err(|_| anyhow::anyhow!("password hashing failed"))?
        .to_string();
    fs::create_dir(&root)
        .await
        .context("Use a new empty storage location")?;
    let installation = Uuid::new_v4();
    fs::write(root.join("installation"), installation.to_string()).await?;
    cluster
        .batch_execute("CREATE DATABASE kraken_system TEMPLATE template0")
        .await?;
    cluster
        .batch_execute("REVOKE ALL ON DATABASE kraken_system FROM PUBLIC")
        .await?;
    let mut db = admin(SYSTEM).await?;
    let tx = db.transaction().await?;
    tx.batch_execute(include_str!("../sql/system.sql")).await?;
    tx.execute(
        "INSERT INTO installation(id,admin_id,login,password_hash) VALUES($1,$2,$3,$4)",
        &[&installation, &Uuid::new_v4(), &username, &hash],
    )
    .await?;
    tx.commit().await?;
    println!("Initialized {installation}");
    Ok(())
}

pub fn name(id: Uuid, generation: i64) -> String {
    format!("krp_{}_g{generation}", id.simple())
}

pub fn directory(id: Uuid, generation: i64) -> Result<PathBuf> {
    Ok(root()?
        .join("projects")
        .join(id.simple().to_string())
        .join(format!("g{generation}")))
}

pub async fn provision(
    system: &Client,
    install: Uuid,
    id: Uuid,
    generation: i64,
    doc: Option<&Value>,
) -> Result<Client> {
    let name = name(id, generation);
    let dir = directory(id, generation)?;
    fs::create_dir_all(dir.parent().unwrap()).await?;
    fs::create_dir(&dir).await?;
    // The only interpolated identifiers are derived from a UUID and a positive counter.
    system
        .batch_execute(&format!("CREATE ROLE {name} NOLOGIN"))
        .await?;
    system
        .batch_execute(&format!("CREATE DATABASE {name} TEMPLATE template0"))
        .await?;
    system
        .batch_execute(&format!(
            "REVOKE ALL ON DATABASE {name} FROM PUBLIC; GRANT CONNECT ON DATABASE {name} TO {name}"
        ))
        .await?;
    let project = admin(&name).await?;
    if let Some(summary) = doc {
        project
            .batch_execute(include_str!("../sql/project.sql"))
            .await?;
        project
            .execute(
                "INSERT INTO identity(project_id,generation,installation) VALUES($1,$2,$3)",
                &[&id, &generation, &install],
            )
            .await?;
        project
            .execute("INSERT INTO project(summary) VALUES($1)", &[summary])
            .await?;
        fs::create_dir(dir.join("blobs")).await?;
        grant(&project, &name).await?;
    }
    Ok(project)
}

pub async fn grant(db: &Client, name: &str) -> Result<()> {
    db.batch_execute(&format!(
        "REVOKE CREATE ON SCHEMA public FROM PUBLIC;
        GRANT USAGE ON SCHEMA public TO {name};
        GRANT SELECT ON identity TO {name};
        GRANT SELECT,UPDATE ON project TO {name};
        GRANT SELECT,INSERT ON commands,layers TO {name};
        GRANT SELECT,INSERT,UPDATE ON frames TO {name}"
    ))
    .await?;
    Ok(())
}
