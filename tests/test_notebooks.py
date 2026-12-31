from pathlib import Path
import pytest


@pytest.mark.parametrize('name,profile',[('00_quickstart_colab','smoke'),('01_pilot_experiment','pilot')])
def test_notebook(name,profile):
    nbformat=pytest.importorskip('nbformat')
    n=nbformat.read(Path('notebooks')/(name+'.ipynb'),as_version=4)
    nbformat.validate(n)
    cells=[c for c in n.cells if c.cell_type=='code']
    for c in cells:
        compile(c.source,name,'exec')
        assert not c.outputs and 'C:\\Users' not in c.source
    env={}
    exec(cells[0].source,env)
    assert env['PROFILE']==profile
    script='\n'.join(c.source for c in cells)
    assert 'files.upload()' in script and 'files.download(' in script
    assert all('run.stage('+str(i)+')' in script for i in range(9))
    assert 'allow_full=True' not in script
