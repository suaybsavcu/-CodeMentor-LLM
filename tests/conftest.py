import sys
from pathlib import Path

# Proje kökünü import yoluna ekle (ingest.py, retriever.py kökte duruyor)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
