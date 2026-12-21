from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'recovery'))
from calibrate import *
import loaded_trials
ROOT_F=Path(__file__).resolve().parent
SEED_F=761509
if __name__=='__main__':
    loaded_trials.SEED=SEED_F
    loaded_trials.build_target(ROOT_F/sys.argv[1])
