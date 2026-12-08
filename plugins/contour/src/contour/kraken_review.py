"""Read the immutable image selection of an explicitly opened Kraken review."""

from pathlib import Path

from kraken_core.safe_files import open_regular_read
from kraken_manager.infrastructure.review.manifest import manifest_from_json


def review_image_selection(
    manifest_path: str, *, input_dir: str | None, cif_dir: str | None,
    output_dir: str | None, frames_per_row: int | None,
) -> tuple[list[str], dict[str, int]]:
    manifest_file = Path(manifest_path).absolute()
    root = manifest_file.parent
    with open_regular_read(manifest_file, root=root) as stream:
        manifest = manifest_from_json(stream.read().decode("utf-8"))
    if input_dir is None or cif_dir is None:
        raise ValueError("Review launch requires its image and CIF directories")
    images_root, vectors_root = Path(input_dir).absolute(), Path(cif_dir).absolute()
    if images_root != root / "images" or vectors_root != root / "vectors":
        raise ValueError("Review manifest does not match the selected image/CIF directories")
    if output_dir is None or Path(output_dir).absolute() != vectors_root:
        raise ValueError("Review output must remain in the package CIF directory")
    images = [item for item in manifest.files if item.role == "image"]
    vectors = {item.frame_id: item for item in manifest.files if item.role == "vector"}
    if not images or {item.frame_id for item in images} != set(vectors):
        raise ValueError("Every review frame requires exactly one image and CIF")
    coordinates = [(item.x, item.y) for item in images]
    if any(x is None or y is None for x, y in coordinates) or len(set(coordinates)) != len(coordinates):
        raise ValueError("Review frame coordinates must be present and unique")
    if frames_per_row is None or frames_per_row < 1:
        raise ValueError("Review launch requires the project frames per row")
    width = frames_per_row
    paths, numbers = [], {}
    for item in images:
        vector = vectors[item.frame_id]
        if (item.x, item.y) != (vector.x, vector.y) or item.x > width:
            raise ValueError("Review image and CIF coordinates do not match the project grid")
        image_path, vector_path = root / item.relative_path, root / vector.relative_path
        if image_path.parent != images_root or vector_path.parent != vectors_root:
            raise ValueError("Review files must belong to their image/CIF directories")
        if image_path.stem.casefold() != vector_path.stem.casefold():
            raise ValueError("Review image and CIF filenames do not form a matching pair")
        for file_path in (image_path, vector_path):
            with open_regular_read(file_path, root=root) as stream:
                if not stream.read(1):
                    raise ValueError(f"Review file is empty: {file_path.name}")
        path = str(image_path)
        paths.append(path)
        numbers[path] = (item.y - 1) * width + item.x - 1
    return paths, numbers
