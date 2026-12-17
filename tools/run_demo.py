"""Launch the live demo dashboard (open this file in VS Code and press Run).

Same as:
  python -m temlim demo --mode adapt --model trained --midi winmm        (PLATFORM = "win")
  python -m temlim demo --mode adapt --model trained --midi coremidi     (PLATFORM = "mac")
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

# "win": MIDI to loopMIDI (Windows)   "mac": MIDI to the virtual source "TEMLIM" (macOS, CoreMIDI)
PLATFORM = "win"
MIDI = {"win": "winmm", "mac": "coremidi"}[PLATFORM]

ARGS = ["demo", "--mode", "adapt", "--model", "trained", "--midi", MIDI]

# replay of a recorded take instead of the gloves:
#ARGS = ["demo", "--mode", "adapt", "--model", "trained",
#       "--replay", "20261117-200153-493902_perform_Perform_2",
#       "--midi", MIDI, "--loop", "--discard"]

if __name__ == "__main__":          # required: the take runs in a spawned process that re-imports this file
    from temlim.cli import main
    sys.argv = [sys.argv[0]] + ARGS
    main()
