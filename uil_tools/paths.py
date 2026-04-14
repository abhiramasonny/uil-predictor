from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "processed"
SCRAPER_BINARY = ROOT / "target" / "release" / "uil_scraper"
