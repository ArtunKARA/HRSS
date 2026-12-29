"""Restore pinned sources without changing the project's Python environment."""
from pathlib import Path
import subprocess
UP=Path(__file__).resolve().parent/'upstream'
SOURCES={
    'DGOT':('MLneuers/DGOT','bb5ea8b54d8c005ef4651cc17110e034d6bfab77'),
    'tab-ddpm':('yandex-research/tab-ddpm','b476257dd460b778ba09eb97f7a51d6490fa17f8'),
    'Diffusion-TS':('Y-debug-sys/Diffusion-TS','566307e6cf2d8095e58de4c6e3a6ae965b69b5b5'),
    'einops-src':('arogozhnikov/einops','ad2c8d67d08cbebb45e1aff2be21dc88635fc695'),
    'tqdm-src':('tqdm/tqdm','0ed5d7f18fa3153834cbac0aa57e8092b217cc16')}
def check():
    UP.mkdir(exist_ok=True)
    for name,(repo,commit) in SOURCES.items():
        path=UP/name
        if not path.exists():
            subprocess.run(['git','clone','--no-checkout','--depth','1',f'https://github.com/{repo}.git',str(path)],check=True)
            subprocess.run(['git','-C',str(path),'fetch','--depth','1','origin',commit],check=True)
            subprocess.run(['git','-C',str(path),'checkout','--detach',commit],check=True)
        def git(*args):
            return subprocess.check_output(['git','-C',str(path),*args],text=True).strip()
        assert git('rev-parse','HEAD')==commit
        assert not git('diff','HEAD','--name-only','--','*.py')
        print(name,commit)
if __name__=='__main__':
    check()
