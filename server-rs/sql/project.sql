CREATE TABLE identity (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    project_id uuid NOT NULL,
    generation bigint NOT NULL,
    installation uuid NOT NULL
);
CREATE TABLE project (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    summary jsonb NOT NULL
);
CREATE TABLE layers (
    id uuid PRIMARY KEY,
    doc jsonb NOT NULL
);
CREATE TABLE frames (
    layer_id uuid NOT NULL REFERENCES layers(id),
    x integer NOT NULL CHECK (x > 0),
    y integer NOT NULL CHECK (y > 0),
    sha256 text NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    revision bigint NOT NULL,
    PRIMARY KEY(layer_id,x,y)
);
CREATE TABLE commands (
    generation bigint NOT NULL,
    request_key text NOT NULL,
    request_body jsonb NOT NULL,
    reply jsonb NOT NULL,
    PRIMARY KEY (generation,request_key)
);
