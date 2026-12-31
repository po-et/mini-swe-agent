from pathlib import Path
import os,sys,subprocess,json,tarfile,shutil
from programbench.utils.load_data import load_all_instances
from programbench.utils.instance_filters import filter_instances
import yaml
root=Path(os.environ["RUNNER_TEMP"])/"pb-check"
root.mkdir()
# A CLI user without a Docker executable must get a useful error before any work starts.
cli=Path(shutil.which("mini-extra"))
env=dict(os.environ,PATH=str(cli.parent), COLUMNS="180")
assert not shutil.which("docker",path=env['PATH'])
instances=filter_instances(load_all_instances(include_tests=False),filter_spec="",slice_spec="0:1",shuffle=False)
assert len(instances)==1
iid=instances[0]['instance_id']
print("PROGRAMBENCH",iid,flush=True)
full="minisweagent.environments.singularity.SingularityEnvironment"
for label,cls,source in [('alias','singularity','cli'),('full',full,'cli'),('config','singularity','yaml'),('skip','docker','cli')]:
    cfg=root/(label+'.yaml')
    out=root/label
    conf={'model':{'model_name':'deterministic','model_class':'deterministic','outputs':[]}}
    if source=='yaml':
        conf['environment']={'environment_class':cls}
    cfg.write_text(yaml.safe_dump(conf))
    archive=out/iid/'submission.tar.gz'
    if label=='skip':
        archive.parent.mkdir(parents=True)
        with tarfile.open(archive,'w:gz'):pass
        old=archive.read_bytes()
    args=[str(cli),'programbench','--slice','0:1','--workers','1','-c','programbench.yaml','-c',str(cfg),'-o',str(out)]
    if source=='cli':args+=['--environment-class',cls]
    r=subprocess.run(args,text=True,capture_output=True,env=env,timeout=75)
    log=r.stdout+r.stderr
    failed='FileNotFoundError' in log and 'docker' in log
    print('PB_CASE',label,'status',r.returncode,'archive',archive.exists(),'tried_missing_docker',failed,'started_workers',bool(list(out.glob('exit_statuses*'))),flush=True)
    if label=='skip':
        assert r.returncode==0 and archive.read_bytes()==old and 'Skipping 1 existing' in log,log[-1900:]
    elif sys.argv[1]=='before':
        assert r.returncode==0 and not archive.exists() and failed,log[-1900:]
    else:
        assert r.returncode==2 and not archive.exists() and not failed and 'Singularity' in log and 'Docker' in log and 'submission.tar.gz' in log and not list(out.glob('exit_statuses*')),log[-1900:]
