"""D62: where the recogniser and the files are (used by transcribe.py and cafe_cuts.py)."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "transcripts")
DEST = "Sources/report-recordings"
WC = os.path.expanduser("~/.local/share/mai-buddy/asr/whisper.cpp/build/bin/whisper-cli")
MODEL = os.path.expanduser("~/.local/share/mai-buddy/asr-gpu/models/ggml-large-v3-turbo.bin")
THREADS = "4"
TMP = os.environ.get("TMPDIR", "lab-profile/cache/scratch")
