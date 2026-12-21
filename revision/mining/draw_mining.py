from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'neural'))
from replay_data import *
WORK=Path(__file__).resolve().parent
NEW_SEED=296131
if __name__=='__main__':
    loaded_trials.SEED=NEW_SEED
    loaded_trials.build_target(WORK/sys.argv[1])
