from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'recovery'))
from calibrate import *
import loaded_trials
from drives import project
DIR=Path(__file__).resolve().parent
NEURAL_SEED=167029
if __name__=='__main__':
    loaded_trials.SEED=NEURAL_SEED
    loaded_trials.build_target(DIR/sys.argv[1])
