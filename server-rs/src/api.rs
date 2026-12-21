use crate::db;
use argon2::{Argon2, PasswordHash, PasswordVerifier};
use axum::{
    Json, Router,
    extract::{FromRequestParts, State},
    http::{HeaderMap, StatusCode, request::Parts},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::sync::Arc;
use tokio::sync::Semaphore;
use tokio_postgres::Client;
use uuid::Uuid;

struct Service {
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
        system,
        installation,
        logins: Semaphore::new(4),
    });
    Router::new()
        .route("/api/v1/health", get(health))
        .route("/api/v1/auth/sessions", post(login))
        .route("/api/v1/session", get(session))
        .route("/api/v1/projects", get(list).post(create))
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
    let rows = app
        .system
        .query(
            "SELECT summary FROM projects WHERE owner_id=$1 AND ready ORDER BY id",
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
    if inserted == 0 {
        let row=app.system.query_one("SELECT request_body,original,ready FROM projects WHERE owner_id=$1 AND request_key=$2",&[&user.id,&key]).await?;
        if row.get::<_, Value>(0) != body {
            return Err(CONFLICT);
        }
        if !row.get::<_, bool>(2) {
            return Err(BUSY);
        }
        return Ok((StatusCode::CREATED, Json(row.get(1))));
    }
    db::provision(&app.system, app.installation, id, 1, Some(&doc)).await?;
    app.system
        .execute("UPDATE projects SET ready=true WHERE id=$1", &[&id])
        .await?;
    Ok((StatusCode::CREATED, Json(doc)))
}
