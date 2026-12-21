; Build with:
;   ISCC packaging\NeuralImageInstaller.iss
; or override defaults:
;   ISCC /DAppVersion=5.3.0 /DBuildDir="D:\builds\NeuralImage" packaging\NeuralImageInstaller.iss

; SourcePath is the directory containing this .iss file. Resolve the default
; build/output directories from it so compilation does not depend on the
; shell's current working directory.
#define ProjectDir AddBackslash(SourcePath) + ".."

#ifndef AppName
  #define AppName "NeuralImage"
#endif

#ifndef AppVersion
  #define AppVersion "6.4.0"
#endif

#ifndef AppPublisher
  #define AppPublisher "NeuralImage"
#endif

#ifndef AppExeName
  #define AppExeName AppName + "-" + AppVersion + ".exe"
#endif

#ifndef BuildDir
  #define BuildDir ProjectDir + "\dist\" + AppName + "-" + AppVersion
#endif

#ifndef OutputDir
  #define OutputDir ProjectDir + "\dist\installer"
#endif

#ifndef AppIdentity
  #define AppIdentity "{{9D56A9E1-465A-4C2A-9FBA-ED7E0060F3C0}"
#endif

[Setup]
AppId={#AppIdentity}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
DefaultDirName={autopf64}\{#AppName}
DefaultGroupName={#AppName}
UninstallDisplayIcon={app}\{#AppExeName}
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
Compression=lzma2
SolidCompression=yes
CompressionThreads=auto
WizardStyle=modern
OutputDir={#OutputDir}
OutputBaseFilename={#AppName}-{#AppVersion}
SetupIconFile={#BuildDir}\_internal\icon.ico
VersionInfoVersion={#AppVersion}
VersionInfoCompany={#AppPublisher}
VersionInfoProductName={#AppName}
PrivilegesRequired=admin
DisableProgramGroupPage=yes
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#BuildDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Registry]
Root: HKLM; Subkey: "Software\Kraken\Plugins\neuralimage"; ValueType: string; ValueName: "Executable"; ValueData: "{app}\{#AppExeName}"; Flags: uninsdeletekey
Root: HKLM; Subkey: "Software\Kraken\Plugins\neuralimage"; ValueType: string; ValueName: "DisplayName"; ValueData: "{#AppName}"
Root: HKLM; Subkey: "Software\Kraken\Plugins\neuralimage"; ValueType: string; ValueName: "Version"; ValueData: "{#AppVersion}"
Root: HKLM; Subkey: "Software\Kraken\Plugins\neuralimage"; ValueType: string; ValueName: "ProtocolVersion"; ValueData: "2.0"

[Run]
Filename: "{app}\{#AppExeName}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent
