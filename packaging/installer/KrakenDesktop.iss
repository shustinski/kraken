#ifndef AppVersion
  #error AppVersion is required. Build via packaging/build_windows.ps1.
#endif
#define RepoRoot AddBackslash(SourcePath) + "..\.."
#ifndef BuildRoot
  #define BuildRoot RepoRoot + "\dist\windows"
#endif

[Setup]
#ifdef AuditAppId
AppId={#AuditAppId}
#else
AppId={{37BAF0D8-1958-4926-A447-E7CE42D8E4A5}
#endif
AppName=Kraken Desktop
SetupIconFile={#RepoRoot}\src\kraken_core\resources\icons\kraken.ico
AppVersion={#AppVersion}
VersionInfoVersion={#AppVersion}
DefaultDirName={autopf}\Kraken Desktop
DefaultGroupName=Kraken
OutputDir={#RepoRoot}\dist\installers
OutputBaseFilename=KrakenDesktopSetup-{#AppVersion}
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
Compression=lzma2
SolidCompression=yes
UninstallDisplayIcon={app}\KrakenDesktop.exe
CloseApplications=no
RestartApplications=no

[Files]
Source: "{#BuildRoot}\KrakenDesktop\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
#ifdef AuditAppId
Name: "{autoprograms}\{#AuditAppId}"; Filename: "{app}\KrakenDesktop.exe"
#else
Name: "{autoprograms}\Kraken Desktop"; Filename: "{app}\KrakenDesktop.exe"
Name: "{autodesktop}\Kraken Desktop"; Filename: "{app}\KrakenDesktop.exe"; Tasks: desktopicon
#endif

[Tasks]
Name: "desktopicon"; Description: "Создать ярлык на рабочем столе"

[Run]
Filename: "{app}\KrakenDesktop.exe"; Description: "Запустить Kraken Desktop"; Flags: nowait postinstall skipifsilent

[Code]
#include "DeploymentGuard.iss"
