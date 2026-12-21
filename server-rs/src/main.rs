mod api;
mod db;
mod project;
mod recovery;
mod supervisor;

use anyhow::{Result, ensure};
use clap::{Parser, Subcommand};
use std::io::Read;
use tokio::io::{AsyncBufReadExt, BufReader};

#[derive(Parser)]
struct Args {
    #[command(subcommand)]
    command: Mode,
}
#[derive(Subcommand)]
enum Mode {
    #[command(hide = true)]
    Project { id: uuid::Uuid },
    Init {
        #[arg(long)]
        username: String,
    },
    Serve {
        #[arg(long)]
        port: u16,
    },
}

#[tokio::main(worker_threads = 4)]
async fn main() -> Result<()> {
    match Args::parse().command {
        Mode::Project { id } => project::run(id).await,
        Mode::Init { username } => {
            let mut password = String::new();
            std::io::stdin().take(1026).read_to_string(&mut password)?;
            db::init(&username, password.trim_end_matches(['\r', '\n'])).await
        }
        Mode::Serve { port } => {
            let system = db::admin(db::SYSTEM).await?;
            let row = system
                .query_one(
                    "SELECT id,pg_try_advisory_lock(74122981) FROM installation",
                    &[],
                )
                .await?;
            ensure!(row.get::<_, bool>(1), "A controller is already running");
            let id: uuid::Uuid = row.get(0);
            ensure!(
                tokio::fs::read_to_string(db::root()?.join("installation")).await?
                    == id.to_string(),
                "Wrong storage root"
            );
            let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await?;
            println!("KRAKEN_ADMIN_READY {}", listener.local_addr()?);
            axum::serve(listener, api::router(system, id))
                .with_graceful_shutdown(shutdown())
                .await?;
            Ok(())
        }
    }
}

async fn shutdown() {
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    loop {
        tokio::select! {
            _=tokio::signal::ctrl_c()=>break,
            line=lines.next_line()=>match line {
                Ok(Some(value)) if value!="stop"=>continue,
                _=>break
            }
        }
    }
}
