from unittest.mock import Mock

import pytest
from PIL import Image

from neuralimage.lib.backend import save_binary_cif_png
from neuralimage.model.image_workers import ConvertCifThread


def test_convert_cif_thread_writes_true_one_bit_png(tmp_path):
    source = tmp_path / 'labels'
    source.mkdir()
    target = tmp_path / 'binary_cif'
    target.mkdir()
    (source / 'frame.cif').write_text('0 0 S 8 8\nB 4 4 4 4;;\n', encoding='utf-8')
    for suffix in ('.jpg', '.jpeg'):
        Image.new('L', (8, 8), 0).save(target / f'frame{suffix}')

    ConvertCifThread(source, target, Mock()).run()

    output_path = target / 'frame.png'
    assert set(target.iterdir()) == {output_path}
    with Image.open(output_path) as binary_mask:
        assert binary_mask.mode == '1'
        assert binary_mask.getextrema() == (0, 255)
    assert output_path.read_bytes()[24] == 1


def test_failed_png_write_preserves_cached_masks(tmp_path, monkeypatch):
    png = tmp_path / 'frame.png'
    jpeg = tmp_path / 'frame.jpg'
    image = Image.new('1', (8, 8))
    image.save(png)
    image.save(jpeg)
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}
    monkeypatch.setattr(Image.Image, 'save', Mock(side_effect=OSError('disk full')))

    with pytest.raises(OSError, match='disk full'):
        save_binary_cif_png(image, png)

    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before
