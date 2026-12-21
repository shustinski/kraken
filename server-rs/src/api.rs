use crate::db;
use crate::project::{Bounds, Change, Layer, Read, Request};
use crate::supervisor::{Slot, Supervisor};
use argon2::{Argon2, PasswordHash, PasswordVerifier};
use axum::{
    Json, Router,
    extract::{FromRequestParts, State},
    http::{HeaderMap, StatusCode, request::Parts},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use axum::{
    body::Bytes,
    extract::{Path, Query},
};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::sync::Arc;
use tokio::sync::OwnedMutexGuard;
use tokio::sync::Semaphore;
use tokio_postgres::Client;
use uuid::Uuid;

struct Service {
    workers: Arc<Supervisor>,
    system: Client,
    installation: Uuid,
    logins: Semaphore,
}
type App = Arc<Service>;
type Result<T> = std::result::Result<T, Problem>;

#[derive(Debug)]
struct Problem(StatusCode, &'static str);
impl IntoResponse for Problem {
    fn into_response(self) -> Response {
        let Self(status, code) = self;
        let body = json!({"type":format!("urn:kraken:problem:{code}"),"status":status.as_u16(),
            "title":status.canonical_reason(),"code":code,"detail":code});
        (
            status,
            [("content-type", "application/problem+json")],
            body.to_string(),
        )
            .into_response()
    }
}
impl From<anyhow::Error> for Problem {
    fn from(error: anyhow::Error) -> Self {
        eprintln!("Server operation failed: {error:#}");
        Problem(StatusCode::SERVICE_UNAVAILABLE, "service.unavailable")
    }
}
impl From<tokio_postgres::Error> for Problem {
    fn from(error: tokio_postgres::Error) -> Self {
        Self::from(anyhow::Error::new(error))
    }
}
const DENIED: Problem = Problem(StatusCode::UNAUTHORIZED, "authentication.required");
const INVALID: Problem = Problem(StatusCode::BAD_REQUEST, "validation.failed");
const BUSY: Problem = Problem(StatusCode::SERVICE_UNAVAILABLE, "service.busy");
const CONFLICT: Problem = Problem(StatusCode::CONFLICT, "idempotency.conflict");

struct User {
    id: Uuid,
    login: String,
}
impl FromRequestParts<App> for User {
    type Rejection = Problem;
    async fn from_request_parts(parts: &mut Parts, app: &App) -> Result<Self> {
        let bearer = header(&parts.headers, "authorization")
            .and_then(|v| v.strip_prefix("Bearer "))
            .ok_or(DENIED)?;
        let digest = Sha256::digest(bearer).to_vec();
        let row=app.system.query_opt("SELECT i.admin_id,i.login FROM sessions s JOIN installation i ON s.principal=i.admin_id
            WHERE s.token_hash=$1 AND s.expires_at>now()",&[&digest]).await?.ok_or(DENIED)?;
        Ok(User {
            id: row.get(0),
            login: row.get(1),
        })
    }
}

fn header<'a>(headers: &'a HeaderMap, key: &str) -> Option<&'a str> {
    headers.get(key)?.to_str().ok()
}
fn request_key(headers: &HeaderMap) -> Result<&str> {
    header(headers, "idempotency-key")
        .filter(|key| !key.trim().is_empty() && key.len() <= 255)
        .ok_or(INVALID)
}

pub fn router(system: Client, installation: Uuid) -> Router {
    let app = Arc::new(Service {
        workers: Supervisor::new(),
        system,
        installation,
        logins: Semaphore::new(4),
    });
    Router::new()
        .route("/api/v1/health", get(health))
        .route("/api/v1/auth/sessions", post(login))
        .route("/api/v1/session", get(session))
        .route("/api/v1/projects", get(list).post(create))
        .route("/api/v1/projects/{id}", get(get_project).patch(rename))
        .route("/api/v1/projects/{id}/layers", get(layers).post(layer))
        .route("/api/v1/projects/{id}/viewport", get(viewport))
        .route(
            "/api/v2/projects/{id}/frames/{layer}/{x}/{y}",
            get(frame).put(save),
        )
        .route("/api/v2/projects/{id}/context", get(context))
        .route(
            "/api/v2/projects/{id}/snapshots/{sid}",
            axum::routing::put(snapshot),
        )
        .route("/api/v2/projects/{id}/restore/{sid}", post(restore))
        .with_state(app)
}
async fn health(State(app): State<App>) -> Result<Json<Value>> {
    app.system.simple_query("SELECT 1").await?;
    Ok(Json(
        json!({"status":"ok","blob_gateway":"proxy","domain_auth":false}),
    ))
}

#[derive(Deserialize)]
struct Credentials {
    username: String,
    password: String,
}
async fn login(State(app): State<App>, Json(input): Json<Credentials>) -> Result<Json<Value>> {
    let _permit = app.logins.try_acquire().map_err(|_| BUSY)?;
    if input.password.len() > 1024 {
        return Err(DENIED);
    }
    let row = app
        .system
        .query_one("SELECT admin_id,login,password_hash FROM installation", &[])
        .await?;
    let id: Uuid = row.get(0);
    let login: String = row.get(1);
    let hash: String = row.get(2);
    let valid = tokio::task::spawn_blocking(move || {
        PasswordHash::new(&hash).is_ok_and(|p| {
            Argon2::default()
                .verify_password(input.password.as_bytes(), &p)
                .is_ok()
        })
    })
    .await
    .map_err(|_| BUSY)?;
    if !valid || input.username != login {
        return Err(DENIED);
    }
    let token = db::random_secret();
    let digest = Sha256::digest(&token).to_vec();
    let expiry:Value=app.system.query_one("INSERT INTO sessions(token_hash,principal) VALUES($1,$2) RETURNING to_jsonb(expires_at)",&[&digest,&id]).await?.get(0);
    Ok(Json(
        json!({"provider":"local","access_token":token,"expires_at":expiry,"principal":{"id":id,"username":login,"display_name":login}}),
    ))
}
async fn session(user: User) -> Json<Value> {
    Json(
        json!({"principal_id":user.id,"provider":"local","subject":user.login,"login":user.login,"display_name":user.login,
        "active":true,"system_roles":["server_admin"]}),
    )
}
async fn list(user: User, State(app): State<App>) -> Result<Json<Value>> {
    // Never wait on a project's worker for the department catalog. Its next
    // successful command reconciles the summary after an interrupted write.
    let rows = app
        .system
        .query(
            "SELECT CASE WHEN dirty THEN summary || jsonb_build_object('summary_pending',true)
                         ELSE summary END
             FROM projects WHERE owner_id=$1 AND ready ORDER BY id",
            &[&user.id],
        )
        .await?;
    Ok(Json(
        json!({"items":rows.iter().map(|r|r.get::<_,Value>(0)).collect::<Vec<_>>()}),
    ))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Create {
    name: String,
    width: i32,
    height: i32,
    orientation: Option<String>,
    storage_profile_id: Option<String>,
    #[serde(default)]
    layer_template: bool,
}

async fn create(
    user: User,
    State(app): State<App>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<(StatusCode, Json<Value>)> {
    let key = request_key(&headers)?;
    let input: Create = serde_json::from_value(body.clone()).map_err(|_| INVALID)?;
    let orientation = input.orientation.as_deref().unwrap_or("y_down");
    if input.name.trim().is_empty()
        || input.name.len() > 512
        || input.width < 1
        || input.height < 1
        || !matches!(orientation, "y_up" | "y_down")
        || input.layer_template
        || input
            .storage_profile_id
            .as_deref()
            .is_some_and(|id| id != "server-postgres")
    {
        return Err(INVALID);
    }
    if header(&headers, "if-match").is_some_and(|r| r != "0") {
        return Err(Problem(StatusCode::CONFLICT, "revision.conflict"));
    }
    let id = Uuid::new_v4();
    let mut doc = json!({"project_id":id,"name":input.name,"width":input.width,"height":input.height,
        "orientation":orientation,"storage_profile":"server-postgres","revision":0,"state":"active"});
    doc["created_at"] = app
        .system
        .query_one("SELECT to_jsonb(now())", &[])
        .await?
        .get(0);
    let inserted = app
        .system
        .execute(
            "INSERT INTO projects(id,owner_id,request_key,request_body,original,summary)
        VALUES($1,$2,$3,$4,$5,$5) ON CONFLICT(owner_id,request_key) DO NOTHING",
            &[&id, &user.id, &key, &body, &doc],
        )
        .await?;
    let (id, doc) = if inserted == 0 {
        let row = app.system.query_one(
            "SELECT request_body,original,id FROM projects WHERE owner_id=$1 AND request_key=$2",
            &[&user.id, &key],
        ).await?;
        if row.get::<_, Value>(0) != body {
            return Err(CONFLICT);
        }
        (row.get(2), row.get(1))
    } else {
        (id, doc)
    };
    // A retry keeps the reserved UUID but cannot trust partially created
    // databases or paths. Never attach or delete them. Only publish once.
    let _slot = app.workers.lock(id).await;
    let attempt = app
        .system
        .query_opt(
            "UPDATE projects SET generation=next_generation, next_generation=next_generation+1
         WHERE id=$1 AND NOT ready RETURNING generation",
            &[&id],
        )
        .await?;
    if let Some(row) = attempt {
        let g: i64 = row.get(0);
        db::provision(&app.system, app.installation, id, g, Some(&doc)).await?;
        app.system.query_one(
            "UPDATE projects SET ready=true WHERE id=$1 AND generation=$2 AND NOT ready RETURNING id",
            &[&id, &g],
        ).await?;
    }
    Ok((StatusCode::CREATED, Json(doc)))
}

async fn generation(app: &App, user: &User, id: Uuid) -> Result<i64> {
    let row = app
        .system
        .query_opt(
            "SELECT generation FROM projects WHERE id=$1 AND owner_id=$2 AND ready",
            &[&id, &user.id],
        )
        .await?
        .ok_or(Problem(StatusCode::NOT_FOUND, "project.missing"))?;
    Ok(row.get(0))
}
async fn locked(app: &App, user: &User, id: Uuid) -> Result<(OwnedMutexGuard<Slot>, i64)> {
    generation(app, user, id).await?;
    let guard = app.workers.lock(id).await;
    let g = generation(app, user, id).await?;
    Ok((guard, g))
}
fn guard_generation(headers: &HeaderMap, g: i64) -> Result<()> {
    match header(headers, "x-kraken-project-generation") {
        None if g == 1 && !headers.contains_key("x-kraken-project-generation") => Ok(()),
        None => Err(Problem(
            StatusCode::CONFLICT,
            "project.client_upgrade_required",
        )),
        Some(value) if value.parse::<i64>() == Ok(g) => Ok(()),
        _ => Err(Problem(StatusCode::CONFLICT, "project.generation_changed")),
    }
}
async fn dispatch(
    app: &App,
    user: &User,
    id: Uuid,
    headers: Option<&HeaderMap>,
    request: Request,
) -> Result<Json<Value>> {
    let (mut slot, g) = locked(app, user, id).await?;
    if let Some(h) = headers {
        guard_generation(h, g)?;
        app.system
            .execute("UPDATE projects SET dirty=true WHERE id=$1", &[&id])
            .await?;
    }
    let reply = slot
        .call(&app.workers, &app.system, app.installation, id, g, &request)
        .await?;
    app.system
        .execute(
            "UPDATE projects SET dirty=false,summary=$1 WHERE id=$2 AND generation=$3 AND dirty",
            &[&reply.summary, &id, &g],
        )
        .await?;
    if reply.status != 200 {
        let code = reply.body.as_str().unwrap_or("project.error");
        return Err(Problem(
            StatusCode::from_u16(reply.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
            match code {
                "idempotency.conflict" => "idempotency.conflict",
                "revision.conflict" => "revision.conflict",
                "layer.missing" => "layer.missing",
                "frame.missing" => "frame.missing",
                "layer.exists" => "layer.exists",
                _ => "validation.failed",
            },
        ));
    }
    Ok(Json(reply.body))
}
async fn write(
    app: &App,
    user: &User,
    id: Uuid,
    h: HeaderMap,
    change: Change,
) -> Result<Json<Value>> {
    let key = request_key(&h)?.to_owned();
    let revision = header(&h, "if-match")
        .and_then(|v| v.trim_matches('"').parse::<i64>().ok())
        .filter(|v| *v >= 0)
        .ok_or(Problem(
            StatusCode::PRECONDITION_REQUIRED,
            "revision.required",
        ))?;
    dispatch(
        app,
        user,
        id,
        Some(&h),
        Request::Write {
            key,
            revision,
            change,
        },
    )
    .await
}

async fn context(user: User, State(app): State<App>, Path(id): Path<Uuid>) -> Result<Json<Value>> {
    let g = generation(&app, &user, id).await?;
    Ok(Json(
        json!({"installation_id":app.installation,"project_id":id,"generation":g,"state":"ready"}),
    ))
}
async fn get_project(
    user: User,
    State(app): State<App>,
    Path(id): Path<Uuid>,
) -> Result<Json<Value>> {
    dispatch(&app, &user, id, None, Request::Read(Read::Project)).await
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Rename {
    name: String,
}
async fn rename(
    user: User,
    State(app): State<App>,
    Path(id): Path<Uuid>,
    h: HeaderMap,
    Json(input): Json<Rename>,
) -> Result<Json<Value>> {
    write(&app, &user, id, h, Change::Rename(input.name)).await
}
async fn layer(
    user: User,
    State(app): State<App>,
    Path(id): Path<Uuid>,
    h: HeaderMap,
    Json(input): Json<Layer>,
) -> Result<(StatusCode, Json<Value>)> {
    Ok((
        StatusCode::CREATED,
        write(&app, &user, id, h, Change::Layer(input)).await?,
    ))
}
async fn layers(user: User, State(app): State<App>, Path(id): Path<Uuid>) -> Result<Json<Value>> {
    dispatch(&app, &user, id, None, Request::Read(Read::Layers)).await
}
async fn viewport(
    user: User,
    State(app): State<App>,
    Path(id): Path<Uuid>,
    Query(bounds): Query<Bounds>,
) -> Result<Json<Value>> {
    dispatch(&app, &user, id, None, Request::Read(Read::Viewport(bounds))).await
}
async fn frame(
    user: User,
    State(app): State<App>,
    Path((id, layer, x, y)): Path<(Uuid, Uuid, i32, i32)>,
) -> Result<Vec<u8>> {
    let data = dispatch(
        &app,
        &user,
        id,
        None,
        Request::Read(Read::Frame(layer, x, y)),
    )
    .await?;
    STANDARD
        .decode(data.as_str().ok_or(BUSY)?)
        .map_err(|_| BUSY)
}
async fn save(
    user: User,
    State(app): State<App>,
    Path((id, layer, x, y)): Path<(Uuid, Uuid, i32, i32)>,
    h: HeaderMap,
    data: Bytes,
) -> Result<Json<Value>> {
    if data.is_empty() {
        return Err(INVALID);
    }
    write(
        &app,
        &user,
        id,
        h,
        Change::Frame {
            layer,
            x,
            y,
            data: STANDARD.encode(data),
        },
    )
    .await
}

async fn snapshot(
    user: User,
    State(app): State<App>,
    Path((id, sid)): Path<(Uuid, Uuid)>,
    h: HeaderMap,
) -> Result<(StatusCode, Json<Value>)> {
    let (_slot, g) = locked(&app, &user, id).await?;
    guard_generation(&h, g)?;
    if let Some(row) = app
        .system
        .query_opt(
            "SELECT project_id,generation FROM snapshots WHERE id=$1",
            &[&sid],
        )
        .await?
    {
        if row.get::<_, Uuid>(0) != id || row.get::<_, i64>(1) != g {
            return Err(CONFLICT);
        }
    } else {
        crate::recovery::snapshot(&app.system, app.installation, id, g, sid).await?;
    }
    Ok((
        StatusCode::CREATED,
        Json(json!({"snapshot_id":sid,"generation":g})),
    ))
}

async fn restore(
    user: User,
    State(app): State<App>,
    Path((id, sid)): Path<(Uuid, Uuid)>,
    h: HeaderMap,
) -> Result<Json<Value>> {
    let (mut slot, g) = locked(&app, &user, id).await?;
    if !h.contains_key("x-kraken-project-generation") {
        return Err(Problem(
            StatusCode::PRECONDITION_REQUIRED,
            "generation.required",
        ));
    }
    guard_generation(&h, g)?;
    let row = app
        .system
        .query_opt(
            "SELECT manifest_hash FROM snapshots WHERE id=$1 AND project_id=$2",
            &[&sid, &id],
        )
        .await?
        .ok_or(Problem(StatusCode::NOT_FOUND, "snapshot.missing"))?;
    let manifest = crate::recovery::verify(sid, id, app.installation, row.get(0))
        .await
        .map_err(|error| {
            eprintln!("Snapshot {sid} rejected: {error:#}");
            Problem(StatusCode::CONFLICT, "snapshot.invalid")
        })?;
    slot.stop().await;
    let next = crate::recovery::restore(&app.system, g, manifest).await?;
    Ok(Json(json!({"project_id":id,"generation":next})))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn generation_is_mandatory_after_restore() {
        let mut h = HeaderMap::new();
        assert!(guard_generation(&h, 1).is_ok());
        assert!(guard_generation(&h, 2).is_err());
        h.insert("x-kraken-project-generation", "1".parse().unwrap());
        assert!(guard_generation(&h, 2).is_err());
        h.insert("x-kraken-project-generation", "2".parse().unwrap());
        assert!(guard_generation(&h, 2).is_ok());
    }
}
