from __future__ import annotations

from pathlib import Path

import pytest

from kraken_manager.infrastructure.projections import rebuild_filesystem_index
from kraken_manager.domain.project import RepresentationKind
from tests.test_work_orders import _project_with_frames, _service


@pytest.mark.parametrize('decision', ['unchanged_return', 'cancel'])
def test_review_decision_updates_linked_work_and_survives_replay(tmp_path, decision):
    service = _service(tmp_path)
    owner, performer, project, layer, images, vectors = _project_with_frames(service, tmp_path / 'source')
    parent = tmp_path / 'usb'
    parent.mkdir()
    order = service.issue_work(
        principal=owner.principal, project_id=project.id, layer_id=layer.id,
        kind='vector_review', placement='external', assignee_id=performer.id,
        coordinates=((1, 1), (2, 1)), image_representation_id=str(images.id),
        vector_representation_id=str(vectors.id), destination_parent=parent, idempotency_key='issue',
    )
    batch = service._projection(project.id).get_review_batch(order.related_batch_id)
    if decision == 'unchanged_return':
        result = service.commit_review_return(
            principal=owner.principal, batch=batch, source=Path(order.destination), idempotency_key='return',
        )
        assert result.batch.state.value == 'awaiting_acceptance'
        service.accept_review(principal=owner.principal, batch=result.batch,
                              candidate_version_ids=(), idempotency_key='accept')
        checked = service.frame_cells(project.id, layer.id, vectors.id)
        assert all(cell.review_status == 'checked' for cell in checked if (cell.x, cell.y) in {(1, 1), (2, 1)})
        expected = 'completed'
    else:
        service.cancel_review_batch(principal=owner.principal, batch=batch, idempotency_key='cancel')
        expected = 'cancelled'
    stored = service._projection(project.id).get_work_order(order.id)
    assert stored.state.value == expected and stored.revision == 1
    with service._uow(str(project.id))() as unit:
        rebuild_filesystem_index(unit._backing_event_store, unit._backing_projections)
    assert service._projection(project.id).get_work_order(order.id) == stored


def test_unreviewed_frames_have_no_matrix_performer(tmp_path):
    """A frame nobody checked must not show an 'Исполнитель'. The author of the displayed
    version is shown in the layer block, never as the matrix performer, so the matrix/detail
    read stays consistent with the viewport read even when the importing principal is itself
    a registered performer (the Atmega1 layout, where every frame's author leaked 'S')."""
    from kraken_manager.domain.identity import Performer
    service = _service(tmp_path)
    owner, _performer, project, layer, images, _vectors = _project_with_frames(service, tmp_path / 'source')
    # Link a performer to the principal that authored every imported frame.
    service.performers.create(Performer.create(
        name="Импортер Проверяющий", color="#aabbcc", principal_id=owner.principal.id))
    cells = service.frame_cells(project.id, layer.id, images.id)
    assert cells and all(c.performer_initials == "" and c.performer_color == "" for c in cells)


def test_review_assignee_is_the_matrix_performer(tmp_path):
    """The matrix 'Исполнитель' is the person who checked the frame, not who vectorized
    it (the latter is shown in the layer block). The assigned reviewer therefore appears
    on reviewed frames while the review is open and stays after it is accepted."""
    service = _service(tmp_path)
    owner, performer, project, layer, images, vectors = _project_with_frames(service, tmp_path / 'source')
    parent = tmp_path / 'usb'
    parent.mkdir()
    order = service.issue_work(
        principal=owner.principal, project_id=project.id, layer_id=layer.id,
        kind='vector_review', placement='external', assignee_id=performer.id,
        coordinates=((1, 1), (2, 1)), image_representation_id=str(images.id),
        vector_representation_id=str(vectors.id), destination_parent=parent, idempotency_key='issue',
    )
    expected_initials = "".join(part[:1] for part in performer.name.split()[:2]).upper()
    reviewing = {(c.x, c.y): c for c in service.frame_cells(project.id, layer.id, images.id)
                 if (c.x, c.y) in {(1, 1), (2, 1)}}
    assert {c.performer_initials for c in reviewing.values()} == {expected_initials}
    assert {c.performer_color for c in reviewing.values()} == {performer.color}
    batch = service._projection(project.id).get_review_batch(order.related_batch_id)
    returned = service.commit_review_return(
        principal=owner.principal, batch=batch, source=Path(order.destination), idempotency_key='return',
    )
    service.accept_review(principal=owner.principal, batch=returned.batch,
                          candidate_version_ids=(), idempotency_key='accept')
    accepted = next(c for c in service.frame_cells(project.id, layer.id, images.id)
                    if c.x == 1 and c.y == 1)
    assert accepted.review_status == 'checked' and accepted.performer_initials == expected_initials
    # The matrix is painted from the tile endpoint, so the reviewer must reach the viewport
    # cells too, not only the frame_cells read used by the detail panel.
    tiles = {(c['x'], c['y']): c for c in service.matrix_viewport(
        project.id, layer_id=layer.id, representation_ids=(images.id,),
        x1=1, y1=1, x2=2, y2=1)['cells']}
    assert {(1, 1), (2, 1)} <= set(tiles)
    assert all(c['review_status'] == 'checked' for c in tiles.values())
    assert {c['performer_initials'] for c in tiles.values()} == {expected_initials}
    assert {c['performer_color'] for c in tiles.values()} == {performer.color}


def test_unchanged_accept_marks_checked_on_source_image_view(tmp_path):
    """A review accepted unchanged must mark every returned frame 'checked' on the
    source-image representation -- the view the operator actually looks at. The completed
    branch used to match only the vector version, so the check stayed invisible on images
    while the vector representation reported it correctly. Staleness is preserved: the
    check is keyed to the reviewed image version, not to any image."""
    service = _service(tmp_path)
    owner, performer, project, layer, images, vectors = _project_with_frames(service, tmp_path / 'source')
    parent = tmp_path / 'usb'
    parent.mkdir()
    order = service.issue_work(
        principal=owner.principal, project_id=project.id, layer_id=layer.id,
        kind='vector_review', placement='external', assignee_id=performer.id,
        coordinates=((1, 1), (2, 1)), image_representation_id=str(images.id),
        vector_representation_id=str(vectors.id), destination_parent=parent, idempotency_key='issue',
    )
    batch = service._projection(project.id).get_review_batch(order.related_batch_id)
    returned = service.commit_review_return(
        principal=owner.principal, batch=batch, source=Path(order.destination), idempotency_key='return',
    )
    service.accept_review(principal=owner.principal, batch=returned.batch,
                          candidate_version_ids=(), idempotency_key='accept')
    image_cells = {
        (cell.x, cell.y): cell.review_status
        for cell in service.frame_cells(project.id, layer.id, images.id)
        if (cell.x, cell.y) in {(1, 1), (2, 1)}
    }
    assert image_cells == {(1, 1): 'checked', (2, 1): 'checked'}
    # The vector representation keeps reporting the check (and staleness is covered by
    # test_new_review_overrides_completed_matrix_marker, which clears the marker when the
    # reviewed version is replaced).
    vector_checked = next(c for c in service.frame_cells(project.id, layer.id, vectors.id) if c.x == 1)
    assert vector_checked.review_status == 'checked'


def test_new_review_overrides_completed_matrix_marker(tmp_path):
    service = _service(tmp_path)
    owner, performer, project, layer, images, vectors = _project_with_frames(service, tmp_path / 'source')
    parent = tmp_path / 'usb'
    parent.mkdir()

    def issue(key):
        destination_parent = parent / key
        destination_parent.mkdir()
        return service.issue_work(
            principal=owner.principal, project_id=project.id, layer_id=layer.id,
            kind='vector_review', placement='external', assignee_id=performer.id,
            coordinates=((1, 1),), image_representation_id=str(images.id),
            vector_representation_id=str(vectors.id), destination_parent=destination_parent,
            idempotency_key=key,
        )

    first = issue('first')
    first_batch = service._projection(project.id).get_review_batch(first.related_batch_id)
    returned = service.commit_review_return(
        principal=owner.principal, batch=first_batch, source=Path(first.destination), idempotency_key='return',
    )
    service.accept_review(principal=owner.principal, batch=returned.batch,
                          candidate_version_ids=(), idempotency_key='accept')
    assert next(cell for cell in service.frame_cells(project.id, layer.id, vectors.id) if cell.x == 1).review_status == 'checked'
    updated = tmp_path / 'updated'
    updated.mkdir()
    (updated / '1_1.cif').write_text('DS 1 1 1;\nL M1;\nB 10 10 0 0;\nDF;\nE\n')
    service.commit_managed_import(
        principal=owner.principal, project=service.get_project(project.id), layer=service.list_layers(project.id)[0],
        representation=vectors,
        plan=service.plan_import_directory(project=project, directory=updated, kind=RepresentationKind.VECTOR),
        idempotency_key='replace-cif',
    )
    assert next(cell for cell in service.frame_cells(project.id, layer.id, vectors.id) if cell.x == 1).review_status == 'not_checked'
    second = issue('second')
    assert second.id != first.id
    assert next(cell for cell in service.frame_cells(project.id, layer.id, vectors.id) if cell.x == 1).review_status == 'in_review'

    second_set = service.create_representation(
        principal=owner.principal, project=service.get_project(project.id), layer=service.list_layers(project.id)[0],
        name="Other CIF", kind=RepresentationKind.VECTOR, source_image_representation_id=images.id,
        active=True, idempotency_key="other",
    )
    service.commit_managed_import(
        principal=owner.principal, project=service.get_project(project.id), layer=service.list_layers(project.id)[0],
        representation=second_set,
        plan=service.plan_import_directory(project=project, directory=updated, kind=RepresentationKind.VECTOR),
        idempotency_key="other-cif",
    )
    assert service.frame_cells(project.id, layer.id, second_set.id)[0].review_status == 'not_checked'
