"""Recover a fully written external package across remote registration failures."""

import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path
from tempfile import mkdtemp
from uuid import uuid4

from kraken_core.safe_files import contained_path, ensure_regular_directory, open_regular_read
from kraken_manager.domain.work_orders import WorkKind, WorkOrder
from kraken_manager.infrastructure.filesystem._atomic import atomic_write_json
from kraken_manager.infrastructure.filesystem._codec import decode_model, encode_model
from kraken_manager.infrastructure.filesystem.locking import ProjectFileLock


def _contents(directory):
    """Include companions, empty directories and unexpected additions in the receipt."""
    root = ensure_regular_directory(directory)
    entries = {}
    for folder, directories, files in root.walk(follow_symlinks=False, on_error=_raise):
        for name in directories:
            child = ensure_regular_directory(folder / name)
            entries[child.relative_to(root).as_posix()] = None
        for name in files:
            child = folder / name
            with open_regular_read(child, root=root) as stream:
                entries[child.relative_to(root).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return entries


def _raise(error):
    raise error


def _check_issued(order):
    marker = "kraken-review.json" if order.kind is WorkKind.VECTOR_REVIEW else "kraken-work.json"
    if not (Path(order.destination) / marker).is_file():
        raise ValueError(f"Работа уже выдана. Подключите накопитель с пакетом: {order.destination}")
    return order


def receipt_path(cache, reference, server, actor):
    identity = json.dumps([server, str(reference), str(actor)], ensure_ascii=True).encode()
    return Path(cache) / (hashlib.sha256(identity).hexdigest() + ".json")


def read_receipt(journal, reference, server, actor):
    with open_regular_read(journal, root=journal.parent) as stream:
        receipt = json.load(stream)
    if receipt["identity"] != [server, str(reference), str(actor)]:
        raise ValueError("Запись о пакете относится к другому серверу, задаче или пользователю.")
    return receipt


def _direct_child(parent, name):
    if not isinstance(name, str) or name in {"", ".", ".."} or any(c in name for c in "/\\:"):
        raise ValueError("Недопустимый каталог в записи о пакете.")
    return contained_path(parent, (name,))


def issue_external_card(*, cache, reference, server, actor, body, key, parent, preflight, prepare, register):
    journal = receipt_path(cache, reference, server, actor)
    journal.parent.mkdir(parents=True, exist_ok=True)
    with ProjectFileLock(journal.with_suffix(".lock")).hold():
        existing = preflight()
        if existing is not None and not journal.exists():
            return _check_issued(existing)
        if parent is None:
            raise ValueError("Выберите каталог внешнего накопителя")
        parent = ensure_regular_directory(parent)
        command = {"body": body, "parent": str(parent), "key": key}
        if journal.exists():
            receipt = read_receipt(journal, reference, server, actor)
            if receipt["command"] != command:
                raise ValueError(f"Для продолжения выдачи выберите исходный каталог и параметры: {receipt['command']['parent']}")
            stage = _direct_child(parent, receipt["stage"])
            if not stage.name.startswith(".kraken-issue-"):
                raise ValueError("Запись указывает на посторонний каталог подготовки.")
            order = decode_model(WorkOrder, receipt["order"])
            target = Path(order.destination)
            if (target != _direct_child(parent, target.name) or target == stage
                    or order.project_id != reference.project_id or order.created_by != actor or order.idempotency_key != key):
                raise ValueError("Запись о пакете не соответствует выбранной задаче или накопителю.")
            expected = receipt["contents"]
            staged = stage.exists()
            if staged:
                source = _direct_child(stage, receipt["folder"])
            if (existing and existing.created_by == actor and existing.idempotency_key == key
                    and existing.id == order.id and existing.destination == order.destination
                    and (not staged or not source.exists()) and target.is_dir()):
                _check_issued(existing)
                if stage.exists():
                    stage.rmdir()
                journal.unlink()
                return existing
            if not staged:
                raise FileNotFoundError(f"Подключите накопитель с подготовленным пакетом: {stage}")
            if set(stage.iterdir()) != {source} or _contents(source) != expected:
                raise ValueError(f"Подготовленный пакет изменён. Файлы сохранены: {source}")
        else:
            stage = Path(mkdtemp(prefix=".kraken-issue-", dir=parent))
            try:
                prepared = prepare(stage)
                source = Path(prepared.destination)
                if source.parent != stage:
                    raise ValueError("Пакет создан за пределами каталога подготовки")
                order = replace(prepared, destination=str(parent / f"{source.name}_{uuid4().hex[:12]}"))
                expected = _contents(source)
                atomic_write_json(journal, {
                    "identity": [server, str(reference), str(actor)],
                    "command": command, "stage": stage.name, "folder": source.name,
                    "order": encode_model(order), "contents": expected,
                })
            except Exception as exc:
                if any(stage.iterdir()):
                    raise RuntimeError(f"Подготовка пакета не завершена. Файлы сохранены: {stage}") from exc
                stage.rmdir()
                raise
        if existing is None:
            try:
                existing = register(order)
            except Exception as error:
                try:
                    existing = preflight()
                except Exception as read_error:
                    raise RuntimeError(f"Статус выдачи не подтверждён. Пакет сохранён: {source}") from ExceptionGroup(
                        "Registration and status check failed", [error, read_error],
                    )
                if existing is None:
                    raise
        own_issue = existing.created_by == actor and existing.idempotency_key == key
        if own_issue and existing.id == order.id and existing.destination == order.destination:
            target = Path(order.destination)
            if target.exists() or target.is_symlink():
                raise FileExistsError(f"Каталог выдачи уже занят. Подготовленный пакет сохранён: {source}")
            source.rename(target)
        else:
            # Another client registered its own package for this card.
            if set(stage.iterdir()) != {source} or _contents(source) != expected:
                raise ValueError(f"Работа выдана другим запросом. Изменённые файлы сохранены: {source}")
            shutil.rmtree(source)
        stage.rmdir()
        journal.unlink()
        if not own_issue:
            raise ValueError("Работа по этой карточке уже выдана другим запросом.")
        return _check_issued(existing)
