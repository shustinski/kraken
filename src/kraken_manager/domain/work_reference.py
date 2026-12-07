"""Stable references to individual work items inside a Kraken project."""

from dataclasses import dataclass
from urllib.parse import urlsplit

from kraken_manager.domain.common import DomainValidationError, validate_uuid


@dataclass(frozen=True, slots=True)
class WorkReference:
    project_id: str
    plan_id: str
    item_id: str

    def __post_init__(self):
        for field in ("project_id", "plan_id", "item_id"):
            object.__setattr__(self, field, validate_uuid(getattr(self, field), field=field))

    @property
    def short_label(self) -> str:
        return "KR-" + self.item_id.replace("-", "")[:12].upper()

    def __str__(self) -> str:
        return f"kraken://work/{self.project_id}/{self.plan_id}/{self.item_id}"

    @classmethod
    def parse(cls, value: str) -> "WorkReference":
        try:
            parts = urlsplit(value.strip())
            _, project, plan, item = parts.path.split("/")
            if parts.scheme != "kraken" or parts.netloc != "work" or parts.query or parts.fragment:
                raise ValueError
            return cls(project, plan, item)
        except ValueError as exc:
            raise DomainValidationError("Вставьте полную ссылку на задачу Kraken") from exc


@dataclass(frozen=True, slots=True)
class DepartmentTaskReference:
    """A manual department task, independent of any project or calendar period."""

    item_id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "item_id", validate_uuid(self.item_id, field="item_id"))

    @property
    def short_label(self) -> str:
        return "KR-D-" + self.item_id.replace("-", "")[:12].upper()

    def __str__(self) -> str:
        return f"kraken://department-task/{self.item_id}"

    @classmethod
    def parse(cls, value: str) -> "DepartmentTaskReference":
        try:
            parts = urlsplit(value.strip())
            _, item = parts.path.split("/")
            if parts.scheme != "kraken" or parts.netloc != "department-task" or parts.query or parts.fragment:
                raise ValueError
            return cls(item)
        except ValueError as exc:
            raise DomainValidationError("Вставьте полную ссылку на задачу отдела Kraken") from exc
