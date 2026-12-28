<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/orca_organizer-hero-dark-en.png">
    <img alt="Organizer: arrange parts by their real outline and fill a plate with more copies" src="assets/readme/orca_organizer-hero-light-en.png" width="100%">
  </picture>
</p>

<h1 align="center">🧩 Organizer</h1>
<p align="center"><b>Arrange parts by their real outline and fill a plate with more copies.</b><br><sub>An OrcaSlicer plugin · by bloodf</sub></p>

<p align="center">
  <a href="https://cloud.orcaslicer.com/p/5bf381fd42d4"><img alt="Install from Orca Cloud" src="https://img.shields.io/badge/Orca_Cloud-Install-00628c?style=for-the-badge"></a>
  <a href="https://github.com/bloodf/orca_organizer/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/bloodf/orca_organizer?style=for-the-badge&color=00628c"></a>
  <img alt="OrcaSlicer 2.5+" src="https://img.shields.io/badge/OrcaSlicer-2.5%2B-555?style=for-the-badge">
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/github/license/bloodf/orca_organizer?style=for-the-badge&color=555"></a>
</p>

<p align="center">
  <a href="#-install">Install</a> · <a href="#-features">Features</a> · <a href="#-how-to-use">How to use</a> · <a href="#-faq">FAQ</a> · <a href="README.pt-BR.md">Português</a>
</p>

## ✨ What it does

OrcaSlicer's built-in Arrange treats every object as its convex hull, so concave parts such as snowflakes, stars, combs and letters are spaced as if they were discs or boxes. Organizer arranges a plate by each object's real top-down outline, so arms and teeth interlock and more parts fit. **Fill** adds copies of the parts that fit. Organizer saves a new project file and asks OrcaSlicer to open it. Your original file stays unchanged.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/orca_organizer-screen-result-dark-en.png">
    <img alt="The Organizer tab after a Fill: 14 objects placed, 23 extra copies added, and the result with Open again and Copy path" src="assets/readme/orca_organizer-screen-result-light-en.png" width="100%">
  </picture>
</p>

## 📦 Install

First find OrcaSlicer's **Plugins** window:

- **Windows and Linux:** click the small ▾ arrow right of **File** at the top-left corner of the OrcaSlicer window, then **Plugins**. (**Plugins** is not inside **File** here.)
- **macOS:** click **File** in the menu bar at the top of the screen (next to **OrcaSlicer**), then **Plugins**.

From Orca Cloud: sign in to Orca Cloud in OrcaSlicer, open **Plugins** and click **Install plugin**. Orca Cloud's plugin list opens in your browser: find *Shape-Aware Arrange* and subscribe, or go straight to the [plugin page](https://cloud.orcaslicer.com/p/5bf381fd42d4). Updates arrive automatically.

From a file:

1. Download `shape_arrange_any.py` from the [latest release](https://github.com/bloodf/orca_organizer/releases/latest).
2. Open **Plugins** as above.
3. Click the small arrow on the left end of the **Install plugin** button and choose **Install local plugin**. The button now reads **Install local plugin**: click it and select the file.
4. Tick **Activate** and allow the thread permission prompt. The arranging runs in the background so OrcaSlicer stays responsive.

| Requirement | Version |
|---|---|
| OrcaSlicer | 2.5 or later (the first with the Python plugin system) |
| System WebView | macOS 14.5 or later (WebKit 17.5), Windows WebView2, Linux WebKitGTK 2.44 or later |
| Python packages | `numpy` 2.x and `pillow` 11 to 13, installed by OrcaSlicer on first install |
| Project | 3MF in millimetres |

## 🧰 Features

<table>
  <tr>
    <td width="50%" valign="top">
      <img alt="Fit shapes closer together: the panel measuring part outlines, 9 of 14" src="assets/orca-cloud/orca_organizer-feature-01-shape-en.png" width="100%">
      <p><b>Fit shapes closer together</b><br>Each part is placed by its real top-down outline and tried at all 360 rotations, in 1° steps.</p>
    </td>
    <td width="50%" valign="top">
      <img alt="Fill the plate with copies: the panel adding copies, 17 so far" src="assets/orca-cloud/orca_organizer-feature-02-fill-en.png" width="100%">
      <p><b>Fill the plate with copies</b><br>Fill takes turns adding copies of the originals that fit. It stops when the plate is full or reaches your copy limit.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img alt="Set spacing and rotation: the Advanced section with the three rotation options and the copy limit" src="assets/orca-cloud/orca_organizer-feature-03-spacing-en.png" width="100%">
      <p><b>Set spacing and rotation</b><br>Set the gap in millimetres and choose any angle, alignment to the bed axes, or no rotation.</p>
    </td>
    <td width="50%" valign="top">
      <img alt="Review the arranged plate: the result with 14 objects placed and the saved copy" src="assets/orca-cloud/orca_organizer-feature-04-review-en.png" width="100%">
      <p><b>Review the arranged plate</b><br>Organizer saves a separate project. The panel lists the placed parts and any that did not fit.</p>
    </td>
  </tr>
</table>

| | Feature | What you get |
|---|---|---|
| | Overhangs | Each footprint is the whole 3D model projected straight down, so nothing is placed under another part's overhang. |
| | Bed edge and excluded areas | The spacing is also kept from the bed edge and from the printer's excluded areas. |
| | Bed edge margin | *Bed edge margin* under **Advanced** keeps an extra band free along every bed edge, on top of the spacing, so a skirt or brim fits (0 to 50 mm, 0 by default). Spacing stays the gap between parts. |
| | Prime tower | On multi-colour plates with the tower enabled and its position saved, Organizer reserves its estimated footprint, including the brim. |
| | Print by object | Parts stay at least the printer's extruder clearance radius apart, and are arranged as convex hulls, because that is what Orca checks. |
| | Repeating patterns | For copies of the same part, the plugin finds how tightly two copies nest, tiles the bed with that pattern and fits the rest into the gaps. |
| | Finer retry | If parts are left over, the plate is tried once more on a 0.25 mm grid, which lets tight shapes interlock. |
| | Order quantities | *Most copies to add when filling* limits additional copies. For 12 of one part including the original, enter 11. Leave it blank to add up to 300. |
| | Remembered settings | Spacing, rotation, the copy limit and the bed edge margin of the last run that started come back after OrcaSlicer restarts. |
| | Progress and Cancel | A run shows its phase and count. **Cancel** stops it at the next checkpoint. A cancelled job never publishes or opens an arranged copy. If a temporary file remains, the panel shows its path and a retry button. |
| | Nothing else changes | Colours, painting, modifiers, per-object settings and the other plates are kept as they are. |
| | Command line | The nesting core also runs on 3MF files outside OrcaSlicer. See [how it works](docs/how-it-works.md#command-line). |

<a id="-how-to-use"></a>
## 🛠️ How to use

1. Select the plate you want to arrange in OrcaSlicer.
2. Click the **Organizer** tab in the main window. It shows the project and the selected plate, and follows your selection.
3. Set **Spacing between parts** and click **Arrange plate N**. To add copies as well, click **Fill plate N**. Paste a number with up to three decimal places and an optional `mm`. If the project or plate changes, check the updated selection and click again.
4. Allow the launch prompt the first time you want to open an arranged copy.
5. Check the result for the number placed and the list of parts parked above the plate. **Open in OrcaSlicer** asks Orca to open the copy. **Copy path** copies its full location.
6. Slice and check the plate in OrcaSlicer before printing.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/orca_organizer-screen-advanced-dark-en.png">
    <img alt="The Organizer tab with Advanced open: rotation options and the limit on extra copies" src="assets/readme/orca_organizer-screen-advanced-light-en.png" width="100%">
  </picture>
</p>

Under **Advanced**, *Keep angle or align to bed axes* lets a part keep its current angle or turn to 0°, 90°, 180° or 270° relative to the bed. For example, a part at 30° can turn to 90°. *Do not rotate* preserves the current angle. *Any angle* tries more orientations and can fit more parts.

If a start goes unconfirmed, choose **Check status** and check **Saved copies** before starting again. The panel never repeats the action automatically.

Where OrcaSlicer has no plugin tabs, click **Run** on *Shape-Aware Arrange* in the **Plugins** window (see [Install](#-install)). It opens the same controls in a panel docked on the right, and both entries share one run.

Organizer uses the requested spacing as a minimum gap between the top-down outlines of placed parts. Stationary parts extending onto the selected plate also occupy space. Positions sit on a 0.5 mm grid, so the real gap is typically about 1 mm larger, up to about 2 mm along slanted edges. The details of every step are in [how it works](docs/how-it-works.md).

## 🔒 Privacy and safety

Organizer works on your computer and makes no network connection. The panel is one offline page embedded in the plugin file, and its tests load it under a content security policy that allows no connections. OrcaSlicer itself downloads `numpy` and `pillow` when the plugin is first installed.

OrcaSlicer exports a snapshot of the open project, including unsaved changes. Organizer writes inside plugin storage. It keeps arranged copies (`<project>-arranged-<date>-<time>-<id>.3mf`), `settings.json`, `organizer-icon.png`, lock files, last-copy markers, recovery folders and temporary files. It tries to remove each job's snapshot from `jobs/<id>/` on success or cancellation. Failed jobs keep snapshots for diagnosis. Organizer retains up to 10 recent job folders and prunes inactive ones older than 30 days.

The plugin leaves the original project and earlier arranged copies intact. It requests permission to run background threads and to ask OrcaSlicer to open the new copy.

The footprint is the model's geometry only. Part brims, supports, skirts and travel moves are not included, and the prime tower is an estimate. The result is an arrangement, not a print check.

## ❓ FAQ

<details>
<summary>Why does it open a copy instead of moving the parts in my project?</summary>

Organizer exports a snapshot, updates the positions in that copy and registers any extra instances added by Fill. The original project has no changes to undo. To go back, return to the source project or open an earlier copy.
</details>

<details>
<summary>The gap between parts is larger than the spacing I set.</summary>

The spacing is a minimum. Parts are placed on a 0.5 mm grid, so the real gap is typically about 1 mm larger, up to about 2 mm along slanted edges. When the plate prints one object at a time, the printer's extruder clearance radius replaces a smaller spacing, and the result says so.
</details>

<details>
<summary>Some parts did not fit. Where are they?</summary>

They are moved into a row above the plate and listed in the result. Lower the spacing, allow automatic rotation, or move some parts to another plate.
</details>

<details>
<summary>Parts overlapped when an object had several instances.</summary>

That was a bug in versions before 0.9.5. The plate's parts were read from a list OrcaSlicer saves in the project, which goes stale when instances are added or removed. Since 0.9.5 every part whose position is on the selected plate is taken. Update to the latest version.
</details>

<details>
<summary>OrcaSlicer crashed on start after I installed the plugin.</summary>

Versions 0.9.0 to 0.9.2 crashed OrcaSlicer on start. This is fixed in 0.9.3. If you see "Could not start: plugin.storage() must be called from a plugin callback", update as well: that one is fixed in 0.9.4.
</details>

<details>
<summary>I do not see the Organizer tab.</summary>

The tab needs an OrcaSlicer with plugin pages, and the number of visible tabs is set under <b>Preferences > General > Plugins > Visible plugin pages</b>. Without the tab, click <b>Run</b> on <i>Shape-Aware Arrange</i> in the <b>Plugins</b> window.
</details>

<details>
<summary>Where are the arranged copies, and can I delete them?</summary>

The plugin stores arranged copies in its storage folder. <b>Copy path</b> copies the full path. The result displays the path if the file could not be opened or the path could not be copied.

<b>Saved copies</b> shows how many arranged files are in the folder and their size. Review any edits and close other OrcaSlicer windows before using <b>Move copies older than 7 days</b>. The current project and last successful copy stay in place. If the selection or eligible files change, review and confirm again.

The panel shows the recovery folder (`removed-<id>`) after the move. You can open a file there or move it back. To free space, review and manually delete files you no longer need. Organizer cannot detect every file open in another application. See [Saved copies](docs/how-it-works.md#saved-copies) for details.
</details>

<details>
<summary>How long does a run take?</summary>

It depends on the parts, the angles to try and your computer. A crowded plate may need a second attempt on a finer grid. Exporting the snapshot can briefly pause the window. The arrangement then runs in the background and the panel shows progress.
</details>

<details>
<summary>Does it account for brims, supports and the prime tower?</summary>

Brims, supports and skirts are outside the part footprint. The prime tower estimate includes its own brim. If the project has no tower coordinates, Organizer reserves no tower space. If just one coordinate is missing, the run stops. Check the plate and the actual tower depth in OrcaSlicer after slicing.
</details>

<details>
<summary>The arranged copy opened in a second OrcaSlicer window.</summary>

Organizer asks the operating system to open a separate file. OrcaSlicer controls which window it opens in. Check your single-instance setting in Preferences. If the copy does not appear, check for unsaved changes and use the saved path to open it manually.
</details>

<details>
<summary>Can parts be mirrored or tilted to fit better?</summary>

No. Parts keep their height and stay on the bed. They only move in X and Y and turn around the vertical axis. The full list of limits is in <a href="docs/how-it-works.md#known-limits">how it works</a>.
</details>

## 🌍 Languages

English, Brazilian Portuguese, Spanish, German, Simplified Chinese, Polish and Russian. The panel follows the language OrcaSlicer runs in and shows English for any other.

## 🧩 More plugins by bloodf

| | Plugin | What it does | |
|:-:|---|---|---|
| <img alt="Organizer icon" src="assets/orca-cloud/orca_organizer-tile.png" width="40"> | 🧩 **Organizer** · you are here | Arrange parts by their real outline and fill a plate with more copies. | |
| <img alt="Embedder icon" src="https://raw.githubusercontent.com/bloodf/embedder/main/assets/orca-cloud/embedder-tile.png" width="40"> | 🧲 [Embedder](https://github.com/bloodf/embedder) | Magnet and NFC pockets, with the pause at the right layer. | [Install](https://cloud.orcaslicer.com/p/58222d4f9e52) |
| <img alt="Print Calculator icon" src="https://raw.githubusercontent.com/bloodf/orca_print_calculator/main/assets/orca-cloud/orca_print_calculator-tile.png" width="40"> | 💰 [Print Calculator](https://github.com/bloodf/orca_print_calculator) | Price every plate: filament, energy, labour, fees and margin. | [Install](https://cloud.orcaslicer.com/p/521c07cf6de2) |
| <img alt="Spooler icon" src="https://raw.githubusercontent.com/bloodf/spooler/main/assets/orca-cloud/spooler-tile.png" width="40"> | 🧵 [Spooler](https://github.com/bloodf/spooler) | Your Spoolman stock inside OrcaSlicer, with what is left on each spool. | [Install](https://cloud.orcaslicer.com/p/50c35dcbd6f3) |
| <img alt="Kobra Control icon" src="https://raw.githubusercontent.com/bloodf/kobracontrol/main/assets/orca-cloud/kobracontrol-tile.png" width="40"> | 🟣 [Kobra Control](https://github.com/bloodf/kobracontrol) | Run the Anycubic Kobra X from OrcaSlicer over your LAN. | [Install](https://cloud.orcaslicer.com/p/59c786285255) |
| <img alt="U1 Control icon" src="https://raw.githubusercontent.com/bloodf/u1control/main/assets/orca-cloud/u1control-tile.png" width="40"> | 🔵 [U1 Control](https://github.com/bloodf/u1control) | Run the Snapmaker U1 from OrcaSlicer: toolheads, camera, files. | [Install](https://cloud.orcaslicer.com/p/55b8c347d443) |
| <img src="https://raw.githubusercontent.com/bloodf/flashforgecontrol/main/assets/orca-cloud/flashforgecontrol-tile.png" alt="Flashforge Control icon" width="40"> | 🟠 [Flashforge Control](https://github.com/bloodf/flashforgecontrol) | Monitor Flashforge prints, temperatures and filament slots over LAN. | [Source](https://github.com/bloodf/flashforgecontrol/tree/main) |
| <img src="https://raw.githubusercontent.com/bloodf/crealitycontrol/main/assets/orca-cloud/crealitycontrol-tile.png" alt="Creality Control icon" width="40"> | 🟢 [Creality Control](https://github.com/bloodf/crealitycontrol) | Follow Creality prints and check CFS slots on supported firmware. | [Source](https://github.com/bloodf/crealitycontrol/tree/main) |

Each plugin works independently. Flashforge Control and Creality Control are available as source code.

## 🤝 Contributing

Bug reports and pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) has the build and test commands, and [docs/](docs/) covers [how the arrangement works](docs/how-it-works.md), [development](docs/development.md) and [releasing](docs/release.md).

## 📄 License

GPL-3.0-or-later. See [LICENSE](LICENSE).

When distributing code, preserve the required notices. Mark and date changes and provide corresponding source when required. This also applies to AI-assisted adaptations. For independent work inspired by the project, I appreciate the optional credit “Inspired by [Organizer](https://github.com/bloodf/orca_organizer) by bloodf”. See [AGENTS.md](AGENTS.md).

<p align="center"><sub>by bloodf</sub></p>
