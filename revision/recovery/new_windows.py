"""Independent noise and starts with the previous fixed loaded-start protocol."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'loaded'))
import loaded_trials
from loaded_trials import *
HOME=Path(__file__).resolve().parent
FRESH=582097

if __name__=='__main__':
    loaded_trials.SEED=FRESH
    loaded_trials.build_target(HOME/sys.argv[1])
