"""The listing generator must preserve the supplied icon bytes."""
import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


class MarketingIconTest(unittest.TestCase):
    def test_listing_tile_preserves_supplied_icon(self):
        spec = importlib.util.spec_from_file_location("compose", ROOT / "assets/marketing/compose.py")
        compose = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(compose)
        icon = (ROOT / "assets/marketing/source/orca_organizer-workshop-tile.png").read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "assets/marketing/source"
            source.mkdir(parents=True)
            (source / "tile.png").write_bytes(icon)
            jobs = [("tile.png", None, "assets/orca-cloud/tile.png", (512, 512))]
            with patch.object(compose, "ROOT", root), patch.object(compose, "HERE", source.parent), \
                    patch.object(compose, "SRC", source), patch.object(compose, "JOBS", jobs), \
                    patch.object(compose, "SCREENS", []), contextlib.redirect_stdout(io.StringIO()):
                compose.main()
            self.assertEqual((root / "assets/orca-cloud/tile.png").read_bytes(), icon)
            manifest = json.loads((source.parent / "asset-manifest.json").read_text())
            self.assertEqual(manifest["exports"][0]["sha256"], compose.hashlib.sha256(icon).hexdigest())
