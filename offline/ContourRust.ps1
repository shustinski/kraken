# The kit contains a compiler sysroot, never the developer's Cargo home.
function Get-KrakenRustRoot {
    param([Parameter(Mandatory)][string]$Toolchains)
    foreach ($relative in @("rust", "rust/.rustup/toolchains/stable-x86_64-pc-windows-msvc")) {
        $root = Join-Path $Toolchains $relative
        if ((Test-Path -LiteralPath (Join-Path $root "bin/cargo.exe")) -and
            (Test-Path -LiteralPath (Join-Path $root "bin/rustc.exe")) -and
            (Test-Path -LiteralPath (Join-Path $root "lib/rustlib/x86_64-pc-windows-msvc/lib"))) {
            return $root
        }
    }
}

function Copy-KrakenRustCompiler {
    param([Parameter(Mandatory)][string]$Source, [Parameter(Mandatory)][string]$Destination)
    foreach ($name in @("bin", "lib", "share/doc/rust")) {
        $from = Join-Path $Source $name
        if (-not (Test-Path -LiteralPath $from -PathType Container)) { throw "Incomplete Rust toolchain: $from" }
        $to = Join-Path $Destination $name
        New-Item -ItemType Directory -Force -Path $to | Out-Null
        Get-ChildItem -LiteralPath $from -Force | Where-Object {
            $_.Extension -ne ".pdb" -and ($name -ne "share/doc/rust" -or $_.Name -ne "html")
        } | ForEach-Object {
            Copy-Item -LiteralPath $_.FullName -Destination $to -Recurse -Force
        }
    }
}

function Install-KrakenRust {
    param([Parameter(Mandatory)][string]$Kit, [Parameter(Mandatory)][string]$SourceRoot)
    $compiler = Get-KrakenRustRoot (Join-Path $Kit "toolchains")
    if (-not $compiler) { throw "A complete Windows x64 MSVC Rust compiler is missing from the kit." }
    $vendor = Join-Path $Kit "dependencies/cargo/vendor"
    if (-not (Test-Path -LiteralPath $vendor -PathType Container)) { throw "Missing Cargo vendor tree: $vendor" }
    $configDir = Join-Path $SourceRoot ".cargo"
    $config = Join-Path $configDir "config.toml"
    $settings = @"
# Kraken offline build
[source.crates-io]
replace-with = "offline-vendor"
[source.offline-vendor]
directory = ".cargo/vendor"
[net]
offline = true
"@
    if ((Test-Path -LiteralPath $config) -and (Get-Content -Raw -LiteralPath $config) -ne $settings) {
        throw "Refusing to overwrite existing project Cargo configuration: $config"
    }
    if (-not (Test-Path -LiteralPath $configDir)) {
        New-Item -ItemType Directory -Path $configDir | Out-Null
        [System.IO.File]::WriteAllText((Join-Path $configDir ".gitignore"), "*", [System.Text.UTF8Encoding]::new($false))
    }
    Copy-KrakenRustCompiler $compiler (Join-Path $configDir "kraken-rust")
    $localVendor = Join-Path $configDir "vendor"
    New-Item -ItemType Directory -Force -Path $localVendor | Out-Null
    Get-ChildItem -LiteralPath $vendor -Directory | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination $localVendor -Recurse -Force
    }
    [System.IO.File]::WriteAllText($config, $settings, [System.Text.UTF8Encoding]::new($false))
    $env:Path = (Join-Path $configDir "kraken-rust/bin") + ";" + $env:Path
}
