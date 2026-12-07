"""Availability of frame issuance on the planning screens."""

from collections.abc import Callable, Collection, Iterable

from kraken_manager.domain.identity import Permission, Performer, Principal
from kraken_manager.domain.work_reference import WorkReference

IssuePlannedFrames = Callable[[WorkReference], bool]


def update_issue_button(button, service, reference: WorkReference | None, *, can_issue: bool, translate):
    pending_reader = getattr(service, "pending_frame_issue", None)
    pending = reference is not None and callable(pending_reader) and pending_reader(reference)
    button.setText(
        translate("Продолжить запись на накопитель…", "Resume writing to drive…")
        if pending else translate("Выдать работу…", "Issue work…")
    )
    button.setEnabled(pending or can_issue)


def issuable_frame_scope(
    plan_state: str | None, state: str, archived: bool,
    layer_ids: Collection[str], frame_ids: Collection[str], work_order_ids: Collection[str],
) -> bool:
    return (
        plan_state in {"draft", "active"} and state in {"planned", "running"}
        and not archived and len(layer_ids) == 1 and bool(frame_ids) and not work_order_ids
    )


def issue_recipients(
    service, principal: Principal, project_id: str, performers: Iterable[Performer] | None = None,
) -> set[str | None]:
    """An assignee can issue their own work. A responsible can also choose an assignee."""
    actor = (
        service.project_session_principal(project_id, principal)
        if hasattr(service, "project_session_principal") else principal
    )
    responsible = Permission.ASSIGN_WORK in service.project_permissions(project_id, actor)
    if performers is None:
        if hasattr(service, "list_project_performers"):
            performers = service.list_project_performers(project_id)
        else:
            performers = service.list_performers()
    recipients: set[str | None] = {
        str(p.id) for p in performers if p.active and (responsible or p.principal_id == actor.id)
    }
    return recipients | {None} if responsible else recipients


def issued_frame_participants(
    service, project, order_ids: set[str], performer_names: dict[str, str],
) -> dict[str, tuple[str, str]]:
    """Resolve linked orders once for the project, including recipients outside the plan's assignees."""
    if not order_ids or project is None:
        return {}
    orders = [order for order in service.work_orders(projects=(project,)) if order.id in order_ids]
    if not orders:
        return {}
    issuers = service.principal_names(project.id, {order.created_by for order in orders})
    if any(order.assignee_id not in performer_names for order in orders):
        if hasattr(service, "list_project_performers"):
            performers = service.list_project_performers(project.id, include_archived=True)
        else:
            performers = service.list_performers(include_archived=True)
        performer_names = {str(person.id): person.name for person in performers}
    return {
        order.id: (issuers.get(order.created_by, str(order.created_by)),
                   performer_names.get(order.assignee_id, str(order.assignee_id)))
        for order in orders
    }


def issue_participant_text(order_ids, participants, translate) -> str:
    lines = []
    for order_id in order_ids:
        if order_id in participants:
            issuer, recipient = participants[order_id]
            lines.append(translate(
                f"Выдал: {issuer} · Получатель: {recipient}", f"Issued by: {issuer} · Recipient: {recipient}",
            ))
    return "\n".join(lines)
