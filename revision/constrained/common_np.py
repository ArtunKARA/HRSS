from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'mining'))
from alarm_cost import *
import loaded_trials
DEST=Path(__file__).resolve().parent
SEED_NP=859373
if __name__=='__main__':
    loaded_trials.SEED=SEED_NP
    loaded_trials.build_target(DEST/sys.argv[1])
