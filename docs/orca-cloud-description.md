# Orca Cloud description

The text of the Orca Cloud listing ([Organizer](https://cloud.orcaslicer.com/p/5bf381fd42d4)). The listing is English only: paste the block below into the description. It fits the 4000-character limit. It links to [README.md](../README.md) for the full description. The images load from `main` on GitHub, so they show once the commit that adds them is merged. The listing slots and image files are in [release.md](release.md).

```markdown
Fit more parts on a plate in OrcaSlicer. Shape-Aware Arrange uses each part’s top-down outline so the arms of stars, letters and other concave shapes can fit between one another.

[Read the full guide](https://github.com/bloodf/orca_organizer/blob/main/README.md)

![Fit shapes closer together](https://raw.githubusercontent.com/bloodf/orca_organizer/main/assets/orca-cloud/orca_organizer-feature-01-shape-en.png)

## Arrange or fill

- **Arrange** repositions the objects on the selected plate.
- **Fill** looks for room to add copies. Set a limit under **Advanced** to control how many copies it can add, up to 300 per run.
- **Bed edge margin** under **Advanced** keeps an extra band of 0 to 50 mm free along every bed edge, on top of the spacing, so a brim or skirt fits.
- Adjust the gap between parts and choose how far the search can rotate them. Keep the current orientation when a part must face a particular way. The search may find different fits with different settings.

![Fill the plate with copies](https://raw.githubusercontent.com/bloodf/orca_organizer/main/assets/orca-cloud/orca_organizer-feature-02-fill-en.png)

## Get started

1. Subscribe, open **Plugins** in OrcaSlicer 2.5.0 or newer, activate **Shape-Aware Arrange** and allow the background thread. OrcaSlicer installs NumPy and Pillow.
2. Select a plate and open the **Organizer** tab. Set **Spacing between parts** and review the options under **Advanced**.
3. Choose **Arrange** or **Fill** for that plate. Check the count and the list of parts that did not fit.

![Set spacing and rotation](https://raw.githubusercontent.com/bloodf/orca_organizer/main/assets/orca-cloud/orca_organizer-feature-03-spacing-en.png)

## Review the new copy

The plugin saves a separate project and can ask OrcaSlicer to open it. Allow the launch prompt if you want it to open. If the copy did not open, use **Open in OrcaSlicer** or **Copy path** in the result. Save a copy outside the plugin folder to keep it.

Check parts near the bed edge, excluded areas and the prime tower. The tower footprint is an estimate. Brims, skirts and supports are outside the outline calculation. Slice and check the preview before printing.

![Review the arranged plate](https://raw.githubusercontent.com/bloodf/orca_organizer/main/assets/orca-cloud/orca_organizer-feature-04-review-en.png)

## Privacy

The plugin works locally without network access. Results go to its own folder. Your original project stays unchanged.

Available in English, Brazilian Portuguese, Spanish, German, Simplified Chinese, Polish and Russian.

## More plugins by bloodf

[Embedder](https://cloud.orcaslicer.com/p/58222d4f9e52) · [Print Calculator](https://cloud.orcaslicer.com/p/521c07cf6de2) · [Spooler](https://cloud.orcaslicer.com/p/50c35dcbd6f3) · [Kobra Control](https://cloud.orcaslicer.com/p/59c786285255) · [U1 Control](https://cloud.orcaslicer.com/p/55b8c347d443)

Source only · [Flashforge Control](https://github.com/bloodf/flashforgecontrol) · [Creality Control](https://github.com/bloodf/crealitycontrol)
```
