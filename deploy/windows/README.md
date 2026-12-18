# Развертывание вычислительного агента Kraken (Windows)

Набор скриптов для рабочего места/узла, на котором compute‑демоны Kraken
(`python -m kraken_agent --daemon <plugin> --profile <profile.json>`) работают
как фоновые задачи и переживают перезагрузку.

## Состав

| Файл | Назначение |
| --- | --- |
| `worker-daemon.ps1` | Супервизор демона одного плагина: рестарты с экспоненциальной задержкой (5с → 5мин), PID-файл, дневная ротация логов с хранением 7 дней. Команды: `run`, `install`, `uninstall`, `start`, `stop`, `status`. |
| `setup-service.ps1` | Регистрация задач по всем профилям (`<KrakenHome>\compute\<plugin>\profile.json`); умеет создать профиль/токен (`-Plugin contour -ServerUrl http://host:8080 -Token ...`). |
| `setup-cron.ps1` | Ежедневная задача уборки (ротированные логи, старый staging). |
| `healthcheck.ps1` | Диагностика узла: Python, импорт `kraken_agent`, профили, токены (DPAPI), запущенные демоны, задачи, сервер `/api/v1/health`, диск, логи. Коды: 0 healthy, 1 degraded, 2 critical. Флаг `-Json`. |
| `rollback.ps1` | Откат кода агента (`-GitRef` или `-FromZip`) с остановкой/перезапуском демонов. |
| `uninstall.ps1` | Снятие задач. `-PurgeData` удаляет общий каталог агента только при удалении всех профилей и несовместим с `-Plugin`. |

## Быстрый старт

```powershell
# 1. Профили уже созданы (compute\<plugin>\profile.json, worker.token через DPAPI)
.\setup-service.ps1 -PythonExe C:\code\kraken\.venv\Scripts\python.exe

# 2. С нуля (создаст профиль contour и защитит токен):
.\setup-service.ps1 -Plugin contour -ServerUrl http://172.20.1.28:8080 `
    -Token <agent-token> -PythonExe C:\code\kraken\.venv\Scripts\python.exe

# 3. Уборка и проверка
.\setup-cron.ps1
.\healthcheck.ps1
```

По умолчанию `KrakenHome = %ProgramData%\Kraken\Agent`; для разработки с
домашним каталогом передавайте `-KrakenHome $env:USERPROFILE\.kraken\agent`.

## Профиль плагина

```json
{
  "server_url": "http://172.20.1.28:8080",
  "resources": { "cpu_threads": 12, "workers": 3, "memory_mb": 32768, "device": "cpu", "vram_mb": 0 },
  "token_file": "C:\\Users\\user\\.kraken\\agent\\compute\\worker.token",
  "plugins_config": "C:\\Users\\user\\.kraken\\agent\\plugin-registry.json"
}
```

Токен хранится защищённым DPAPI (пишет `setup-service.ps1` через
`kraken_server.configuration.protect_secret`); открытый текст тоже читается
демоном, но не рекомендуется.

## Задачи и файлы состояния

- Задача логина: `Kraken Agent <plugin>` (schtasks, `/SC ONLOGON`).
- PID/флаг остановки: `<KrakenHome>\run\worker-<plugin>.pid|.stopped`.
- Логи: `<KrakenHome>\logs\worker-<plugin>.log` (ротация по дням, 7 дней истории).

## Диагностика и откат

```powershell
.\worker-daemon.ps1 -Command status -Plugin contour
.\healthcheck.ps1 -Json            # для мониторинга
.\rollback.ps1 -SourceRoot C:\code\kraken -GitRef v1.0.0-rc.0
```
