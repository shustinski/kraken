# Cartograph

Cartograph is a Kraken Qt plugin for navigating large SEM frame arrays and
stitching a local 3×3 neighborhood without building a global mosaic.

v1 is a vertical slice: load a tile grid, place tiles nominally, register the
12-edge 4-neighborhood of a 3×3 window, optimize translations, persist
diagnostics, and render a local mosaic.

## Run

```powershell
cd plugins\cartograph
uv sync --extra dev
uv run python -m cartograph
```

Headless 3×3 slice:

```powershell
uv run python -m cartograph --grid path\to\tiles --center-row 1 --center-col 1 --output mosaic.png --diagnostics block.json
```

Filenames follow Kraken import mapping ``x_y`` (1-based column_row), or a
``grid.json`` manifest. Optional stage coordinates belong in the manifest or a
``.stage.json`` sidecar.

## All overlapping 2×2 blocks

For a numbered folder, set **Кадров в строке** and the horizontal and vertical
overlap in pixels (150 per axis by default). Click **Создать проект** and save the frame catalog as JSON.
The matrix opens without registration. Use **Проект → Открыть проект…** to reopen it.
Double-click the frame matrix tab or choose **Проект → Отсоединить матрицу кадров**
to use it in a separate window. Closing that window returns the matrix to its tab.
Choose **Проект → Сшить слой** to process the open project. Results go into a quartet subfolder beside the project JSON.
Each complete 2×2 is fitted independently. Adjacent blocks reuse their shared pair measurement.

The sortable table shows one row per quartet. Its closure vector compares
the two paths from the upper-left to the lower-right frame, and the default
order puts the largest closure error first. **Матрица невязок** opens a Kraken
frame matrix: green means zero error, red means 32 pixels or more, gray means
a measurement is missing, and a blue border marks a manually edited seam.

The right-hand table shows coordinates (row, column) and closure magnitude. Edited rows are green.
Select a row or a matrix cell and choose a corner. Space switches its two seams.
The viewport shows both frames in full. Only the overlap uses the selected mode: saturated addition, normalized multiplication,
bitwise XOR, a red/blue overlay, 50/50 average, hard seam, difference or feathering. Page Down and Page Up navigate the sorted table.
Arrow keys move that corner relative to its neighbor by one pixel at a time.
Ctrl+Z undoes the last edit. Both quartets sharing the seam update immediately.
The 3×3 fit uses the same edited displacement. Automatic measurements and
manual overrides are stored separately in the user's Kraken/Cartograph
application data directory; an explicit cache directory isolates the session.

Completed blocks are saved progressively as JSON and full-resolution PNG.
If the measured seams leave disconnected parts, each part keeps its internal
alignment and is anchored at its nominal location. The table identifies these
anchors and the map marks the block with a cross.
The completed run writes `shifts.csv` (seams) and `closures.csv` (quartets).
Edited mosaics and tables refresh in the background once the batch is idle.
During a run, **Сохранить таблицу CSV**
exports the rows already displayed. To continue a stopped run, select the same
project with the same inputs and settings. The calculation reuses completed blocks.

## Tests

```powershell
uv run pytest
```
