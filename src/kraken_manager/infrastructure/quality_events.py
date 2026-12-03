"""Backend-neutral quality reads and reverse artifact lookup."""

from kraken_manager.application.quality import QualityService
from kraken_manager.domain.quality import QualityIssue


def list_quality_issues(events, project_id, *, artifact_version_id=None, frame_id=None):
    return QualityService.list_issues(
        events, project_id, artifact_version_id=artifact_version_id, frame_id=frame_id,
    )


def quality_history(events, project_id, issue_id):
    history = QualityService.load_history(events, project_id, issue_id)
    return tuple({
        "event_id": event.event_id, "revision": event.revision, "operation": event.event_type,
        "actor_id": str(event.actor.principal_id), "at": event.recorded_at.isoformat(),
        "issue": QualityIssue.from_dict(event.payload["issue"]).to_dict(),
    } for event in history)
