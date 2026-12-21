//! A short map lock selects the project. Only that project's lock spans IPC.
use crate::{
    db,
    project::{Boot, Reply, Request, receive, send},
};
use anyhow::{Result, ensure};
use std::{
    collections::{HashMap, VecDeque},
    process::Stdio,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::{
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::{Mutex, OwnedMutexGuard, OwnedSemaphorePermit, Semaphore},
    time::{sleep, timeout},
};
use tokio_postgres::Client;
use uuid::Uuid;

#[derive(Default)]
pub struct Slot {
    worker: Option<Worker>,
    failures: VecDeque<Instant>,
}
pub struct Supervisor {
    slots: Mutex<HashMap<Uuid, Arc<Mutex<Slot>>>>,
    capacity: Arc<Semaphore>,
}
struct Worker {
    process: Child,
    input: ChildStdin,
    output: ChildStdout,
    generation: i64,
    last: Instant,
    _permit: OwnedSemaphorePermit,
}
impl Supervisor {
    pub fn new() -> Arc<Self> {
        let supervisor = Arc::new(Self {
            slots: Mutex::new(HashMap::new()),
            capacity: Arc::new(Semaphore::new(8)),
        });
        let weak = Arc::downgrade(&supervisor);
        tokio::spawn(async move {
            loop {
                sleep(Duration::from_secs(30)).await;
                let Some(s) = weak.upgrade() else { return };
                let slots: Vec<_> = s.slots.lock().await.values().cloned().collect();
                for slot in slots {
                    if let Ok(mut guard) = slot.try_lock()
                        && guard
                            .worker
                            .as_ref()
                            .is_some_and(|w| w.last.elapsed() >= Duration::from_secs(600))
                    {
                        guard.stop().await;
                    }
                }
            }
        });
        supervisor
    }
    pub async fn lock(&self, id: Uuid) -> OwnedMutexGuard<Slot> {
        let slot = self.slots.lock().await.entry(id).or_default().clone();
        slot.lock_owned().await
    }
    async fn launch(
        &self,
        system: &Client,
        installation: Uuid,
        id: Uuid,
        generation: i64,
    ) -> Result<Worker> {
        let permit = self.capacity.clone().try_acquire_owned()?;
        let name = db::name(id, generation);
        let password = db::random_secret();
        system
            .batch_execute(&format!("ALTER ROLE {name} LOGIN PASSWORD '{password}'"))
            .await?;
        let mut command = Command::new(std::env::current_exe()?);
        command
            .arg("project")
            .arg(id.to_string())
            .env_clear()
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .kill_on_drop(true);
        #[cfg(windows)]
        if let Some(win) = std::env::var_os("SystemRoot") {
            command.env("SystemRoot", win);
        }
        let mut process = command.spawn()?;
        let mut input = process.stdin.take().unwrap();
        let mut output = process.stdout.take().unwrap();
        let boot = Boot {
            installation,
            generation,
            directory: db::directory(id, generation)?,
            port: db::port()?,
            password,
        };
        send(&mut input, &boot).await?;
        let confirmed: Uuid = receive(&mut output).await?;
        ensure!(confirmed == id, "project identity mismatch");
        system
            .batch_execute(&format!("ALTER ROLE {name} NOLOGIN"))
            .await?;
        eprintln!(
            "Started project {id} generation {generation} pid {:?}",
            process.id()
        );
        Ok(Worker {
            process,
            input,
            output,
            generation,
            last: Instant::now(),
            _permit: permit,
        })
    }
}
impl Slot {
    pub async fn stop(&mut self) {
        if let Some(mut worker) = self.worker.take() {
            drop(worker.input);
            if timeout(Duration::from_secs(3), worker.process.wait())
                .await
                .is_err()
            {
                let _ = worker.process.kill().await;
            }
        }
    }
    pub async fn call(
        &mut self,
        manager: &Supervisor,
        system: &Client,
        installation: Uuid,
        id: Uuid,
        generation: i64,
        request: &Request,
    ) -> Result<Reply> {
        if let Some(w) = self.worker.as_mut() {
            if w.process.try_wait()?.is_some() {
                self.failures.push_back(Instant::now());
                self.worker = None;
            } else if w.generation != generation {
                self.stop().await;
            }
        }
        self.failures
            .retain(|t| t.elapsed() < Duration::from_secs(300));
        ensure!(
            self.failures.len() < 3,
            "repeated failures for {id}, backoff"
        );
        // Take ownership before I/O. A cancelled HTTP operation must never leave
        // a pending response for another caller or a half-written IPC frame.
        let mut worker = match self.worker.take() {
            Some(w) => w,
            None => {
                timeout(
                    Duration::from_secs(5),
                    manager.launch(system, installation, id, generation),
                )
                .await??
            }
        };
        let result = timeout(Duration::from_secs(15), async {
            send(&mut worker.input, request).await?;
            receive::<_, Reply>(&mut worker.output).await
        })
        .await;
        match result {
            Ok(Ok(reply)) => {
                worker.last = Instant::now();
                self.worker = Some(worker);
                Ok(reply)
            }
            err => {
                self.failures.push_back(Instant::now());
                err?
            }
        }
    }
}
