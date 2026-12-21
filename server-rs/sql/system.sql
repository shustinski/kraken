CREATE TABLE installation (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    id uuid NOT NULL UNIQUE,
    admin_id uuid NOT NULL UNIQUE,
    login text NOT NULL CHECK (length(login) BETWEEN 1 AND 100),
    password_hash text NOT NULL
);
CREATE TABLE sessions (
    token_hash bytea PRIMARY KEY,
    principal uuid NOT NULL REFERENCES installation(admin_id),
    expires_at timestamptz NOT NULL DEFAULT now() + interval '8 hours'
);
CREATE TABLE projects (
    id uuid PRIMARY KEY,
    owner_id uuid NOT NULL REFERENCES installation(admin_id),
    request_key text NOT NULL,
    request_body jsonb NOT NULL,
    original jsonb NOT NULL,
    summary jsonb NOT NULL,
    generation bigint NOT NULL DEFAULT 1 CHECK (generation > 0),
    next_generation bigint NOT NULL DEFAULT 2 CHECK (next_generation > generation),
    ready boolean NOT NULL DEFAULT false,
    dirty boolean NOT NULL DEFAULT false,
    UNIQUE(owner_id, request_key)
);
CREATE TABLE snapshots (
    id uuid PRIMARY KEY,
    project_id uuid NOT NULL REFERENCES projects,
    generation bigint NOT NULL,
    manifest_hash text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
