# How Organizer works

What the plugin does with a plate, step by step, and where its limits are. The short version is in the
[README](../README.md); building and testing are in [development.md](development.md).

Organizer is listed in OrcaSlicer's Plugins window and on Orca Cloud as *Shape-Aware Arrange*; its tab in
the main window is called **Organizer**.

## The arrangement

1. Exports a copy of the current project, unsaved changes included.
2. Rasterizes each object's footprint at every candidate rotation.
3. Places parts largest-first. FFT collision search finds the position that
   keeps the layout's bounding box smallest while staying the set spacing
   away from other parts, the bed edge and any excluded areas.
   If parts are left over, or when filling, it also tries a repeating
   pattern for copies of the same part: it finds how tightly two copies nest,
   also as pairs with one copy turned half a turn (when rotation is on),
   tiles the bed with that pattern and fits the rest into the gaps. For the
   most promising rotations the distance between copies is measured again on
   pixels up to 8 times finer than the grid, and the pattern is tried in
   every direction, so rows of small parts reach across the whole bed. The
   result that places more parts wins. At most two axis-aligned grids, using
   only allowed rotations, are also compared after their gaps have been filled:
   a slightly slanted repeating pattern can otherwise waste a remaining band
   beside a prime tower. Originals take priority over added copies; a tie keeps
   the earlier layout. This is still a bounded heuristic, not a guarantee of
   the mathematically fullest possible layout.
4. Rewrites the moved items' transforms and registers any new instances in
   the copy. Organizer reparses the model XML and checks the object IDs and
   transforms before saving a new file. It asks OrcaSlicer to open that file.
   The source and earlier arranged copies stay unchanged.

Organizer checks top-down footprints and preserves height.

- **X/Y:** each footprint is the whole 3D model projected straight down, so
  an overhang at any height reserves its space. Nothing is placed under
  another part's overhang.
  A part belongs to the first plate its bounds touch. A stationary part
  extending onto the selected plate still blocks its footprint there. This
  includes parts on locked plates and parts marked as non-printing.
- **Z:** parts keep their height and stay on the bed. They only move in X/Y
  and turn around the vertical axis.
- **Prime tower.** On multi-colour plates with the tower enabled and a
  saved position, Organizer reserves the rotated footprint with its brim.
  The estimated depth is at least the tower's width. List entries belong
  to their original plate even if earlier entries are blank. A single
  global coordinate applies to every plate. If either list or coordinate
  is present, both axes must be valid for this plate. Projects with neither
  coordinate have no tower reservation. Check the tower after slicing.

- **Print by object:** when the plate prints one object at a time, the
  print head drops between finished parts. Parts are then kept at least
  the printer's extruder clearance radius apart in X/Y, even if the spacing
  you set is smaller. Orca checks this clearance between the parts' convex
  hulls, so in this mode each part is arranged as its convex hull and
  concave parts do not interlock. Height and print order are still checked
  by Orca.

The footprint is the model's geometry only: part brims, supports, skirts
and travel moves are not included. The result is an arrangement, not a
print check; slice and review it in Orca before printing.

Orca 2.5 plugins can read the model but cannot move objects, so the plugin
works on a copy and reopens it. Colors, painting, modifiers, per-object
settings and other plates are kept.

## Using it, in detail

1. Select the plate you want to arrange in OrcaSlicer.
2. Click the **Organizer** tab in the main window. It has **Arrange** and
   **Fill** one click away, so you never open the Plugins window or run a
   script. The tab shows the project, the selected plate and its object
   count, and follows your selection. Where the host has no plugin tabs
   (see Known limits), click **Run** on *Shape-Aware Arrange* in
   the **Plugins** window instead (▾ next to **File** on Windows and Linux,
   **File > Plugins** on macOS): it opens the same controls in a panel docked
   on the right.
3. Set the spacing and click **Arrange plate N**. Everything else is
   automatic: every part tries all 360 rotations (1° steps) and keeps the one
   that packs best. All angles are screened on a coarse grid, and the best 8
   are re-checked at full precision. If parts are left over, the plate is retried once on a finer
   0.25 mm grid, which lets tight shapes interlock.
   A plate locked in OrcaSlicer (Lock current plate) is not arranged or
   filled, the same as OrcaSlicer's own Arrange: unlock it first.
   **Fill plate N** first places the originals, then takes turns adding
   copies of originals that fit. An object that did not fit is listed in
   the result and gets no copies. Numbers distinguish duplicate names.
   The turns also apply to repeating patterns. Smaller objects keep
   filling gaps once larger ones stop fitting. The panel lists how many
   copies it added for each object. Set *Most copies to add when filling*
   under **Advanced** to limit additional copies. For 12 parts including
   one original, enter 11. Leave it empty to add as many copies as fit,
   up to 300. A fill that reaches the limit early is centred on the plate.
4. Allow the launch prompt the first time you want to open an arranged
   copy. Check the result for the number placed and the list of parts
   parked above the plate. **Open in OrcaSlicer** asks Orca to open the
   saved file. **Copy path** copies its full location. The panel shows
   the path if opening fails or copying is unavailable or fails.

Spacing is the minimum gap used when placing a part. The 0.5 mm grid
typically adds about 1 mm, sometimes 2 mm along slanted edges. Paste a
non-negative value with up to three decimal places and an optional `mm`.
A single point or comma means a decimal separator. For grouped values,
use the separators of the panel language, such as `1,234.5` in English.

Under **Advanced**, *Keep angle or align to bed axes* tries the original
angle and 0°, 90°, 180° and 270° relative to the bed. A part at 30° may
end up at 90°, a change of 60°. *Do not rotate* keeps the original angle.
*Any angle* tries more orientations and may fit more parts.

*Bed edge margin* (also under **Advanced**, 0 to 50 mm, 0 by default) keeps
an extra band free along every edge of the bed, on top of the spacing, so a
skirt or brim fits. Spacing stays the gap between parts; the margin only
moves the usable boundary inward. Excluded areas keep their size. A margin
that leaves no room on the bed stops the run and names the largest value
that fits. The command line takes it as `--margin 5`.

The tab and dock share one job. Both send the project selection and plate
shown on the button. If either changed before export, review the refreshed
selection and click again. The host supplies a path, plate and object count.
It cannot distinguish two unsaved projects with the same visible state.
Organizer remembers spacing, rotation, the Fill limit and the margin in `settings.json`
after export succeeds and the worker starts. A failed start keeps the
previous settings.

**Cancel** takes effect at the next checkpoint. The worker writes to
`jobs/<id>/arranged.tmp` in the plugin's storage folder. A cancelled job
never opens or publishes this file. If the file is locked, the panel shows
its path. Close the program using it and choose **Retry file removal**.
The retry checks that the temporary file still belongs to that job.
Before and after publication Organizer checks that the copy is still the
same regular file (not a link) with exactly the bytes it wrote (SHA-256).
Times and attributes are not compared: antivirus scanners and sync clients
change them without touching the content.
Organizer also tries to remove the input snapshot on success or cancellation.
Failed runs keep their snapshots for diagnosis. When another run starts,
Organizer keeps up to 10 recent job folders and prunes inactive ones older
than 30 days.

If you close the panel or switch tabs, the run continues. When you return,
the plugin can publish a completed temporary file without opening it.
**Open in OrcaSlicer** asks Orca to load a saved result. The panel flags
results that belong to a different selection. If it cannot confirm a start
within 10 seconds, check the job status and saved copies before starting
again. **Check status** asks for the current job without repeating the run.

### Saved copies

Organizer publishes `<project>-arranged-<date>-<time>-<id>.3mf` in plugin
storage using a hard link. If the name is taken or the filesystem cannot
create the link, the save fails without overwriting anything. Organizer verifies the published
file against the checksum of the ZIP written by the worker.

**Saved copies** shows the number and size of arranged files in the storage
folder. **Move copies older than 7 days** offers only eligible files, excluding
the current project and the last successful copy. Check for edits or open
files before confirming. Another Organizer window sharing this folder blocks
cleanup. Close it and check again. If the files or selection change, review
the new offer. A failed directory check disables cleanup. Organizer checks the contents
before and after moving each file. On macOS and Linux it also checks for advisory file
locks. If an edit arrives during a move, Organizer stops and tries to restore the file
without overwriting a newer save. Check the recovery folder for files already moved.

OrcaSlicer cannot list every file open in other applications or in windows
without Organizer. The plugin therefore moves confirmed files to a recovery
folder named `removed-<id>` in plugin storage. The panel shows its location.
Open a file there or move it back to recover it. Moving files does not free
disk space. Review them before manually deleting any you no longer need.

## Organizer tab and the Script

The plugin registers two entries that drive one run (they share state):

- **Organizer** is a Pages capability: a tab in the main window, built when
  first shown. Orca's Pages API only offers tabs, so the plugin does not add
  a toolbar button or menu item.
- **Shape-Aware Arrange** is the Script (Plugins window > Run). It stays for
  hosts and workflows that use it, and opens the same controls docked.

**Language.** The panel is in English, Brazilian Portuguese (pt-BR), Spanish, German, Simplified Chinese, Polish and Russian. It
uses the language OrcaSlicer's UI runs in (`orca.host.app_info()["language"]`
from Orca's Host API in OrcaSlicer 2.5 and later; `orca.host.app_language()` on
older nightly builds) and falls back to the browser's language when the host
does not tell. Any other language shows English. Part and file names, paths and
the technical details of an unexpected error are shown as they are. A failure
says what went wrong and what to try next, in the panel's language; the raw
error is never part of a sentence: it is behind a closed *Technical details*
disclosure, with a Copy button, when the cause is not one the plugin knows.
"Open in OrcaSlicer" only asks Orca to open the saved file: what Orca
does with its current project or windows was not tested, so the panel does not
say. When the plugin does not answer, the tab says so and offers **Try again**,
which asks the plugin for its state again (the host has no API to reload a tab).

If the host connection is missing at startup, the panel shows a connection
notice and tries to bind again automatically. The plugin owns the run.
When you reload the tab, it asks the plugin for the current job. Only the
UI thread sends messages to the tab. A visible tab polls every second
during a run and every three seconds while idle. A host without the Pages
capability loads the plugin without the tab and keeps the Script.

## Command line

The nesting core also runs outside OrcaSlicer on 3MF files in millimetres
(other units are refused):

```sh
uv run --python 3.12 --with numpy --with pillow python shape_arrange.py \
    in.3mf out.3mf --plate 1 --spacing 2 --auto --preview plate.png
```

Add `--fill` to fill the plate with copies, and `--copies N` to add at most N of them.

`--auto` uses the plugin's settings: 1° steps on a 0.5 mm grid, and one
retry on a 0.25 mm grid with 15° steps if parts are left over. Use `--step`
and `--res` instead to choose the rotation step and grid size yourself;
`--step 0` keeps every part's orientation. The CLI writes to the `dst` you
give it, replacing an existing file there. Use a separate destination to
keep the input. With a nonzero step, the candidates include the original
angle and absolute multiples of the step relative to the bed.

Pass `--bed 270x270` for plain 3MF files that carry no printer settings.
Both dimensions must be finite and positive. Real printer profiles may use
negative coordinates. Invalid bed or clearance values stop the run.

## Known limits

- Parts are not mirrored or tilted; only rotation about Z is tried.
- Only 3MF files in millimetres are accepted. In the model's `<build>`
  section, element prefixes bound to the 3MF core namespace are supported;
  a layout the plugin cannot edit safely is refused with an error.
- The Organizer tab needs a host with the Pages capability, and the tab
  count is set by the host (Preferences > General > Plugins > Visible
  plugin pages). Orca documents no toolbar, menu or shortcut API for
  plugins, so none is used. How a real host delivers `post_message`, when it
  calls `get_ui()` again after a reload and how it lays out the tab were
  not tested in OrcaSlicer; the plugin recovers by asking for state.
- Seven languages exist (en, pt-BR, es, de, zh-CN, pl, ru), and the wording of the last six was not reviewed by a
  native speaker beyond the author. The panel's own colors (buttons, errors)
  were chosen for contrast on the light and dark backgrounds it detects; the
  colors Orca really passes were not measured. The panel is a Vue 3 + Tailwind CSS app
  (`ui/`); it was exercised in headless Chrome with a mock host bridge, never in
  OrcaSlicer's WebView. Its layout uses CSS container queries and `color-mix()`
  and an embedded Manrope font; how the macOS, Windows and Linux WebViews draw
  them was not checked.
- On a host with the Pages capability, disabling or reloading the plugin
  during a run cancels it. The worker stops at the next checkpoint.
  A locked temporary file may remain in the job folder. The plugin logs
  its path if the panel has already closed. A host without Pages has no
  unload hook, so its worker may continue after the panel closes.
- OrcaSlicer exports the snapshot on its UI thread. A large project
  may pause the window briefly. The worker plans the arrangement and
  writes the temporary file in the background. Auto tests many angles
  and a crowded plate can need a second attempt on a finer grid.
- Organizer asks the operating system to open the saved copy. OrcaSlicer
  controls which window it opens in. If the copy does not appear, check
  for unsaved changes first and open the saved file manually.
