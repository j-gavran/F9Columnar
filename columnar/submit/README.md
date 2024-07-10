# Batch submission

## [aCT](https://doc.vega.izum.si/arc/)

ARC Control Tower (aCT) is a system for submitting and managing payloads on ARC (and other) Computing Elements. It is used to submit jobs on sites in Slovenia.

### Voms proxy setup

Note that it is recommended to be in `/atlas/si` group and make the proxy with it. Active it using (in a separate terminal):

```shell
setupATLAS
lsetup emi
voms-proxy-init --valid 96:0 --voms atlas:/atlas/si
```

To propagate the proxy to the system use `act proxy`.

### Configuration

Common aCT config is provided in [`config/act-client/config.yaml`](config/act-client/config.yaml). To use it, copy the file to `~/.config/act-client/config.yaml`.

### Installation

First get the python binary path from the environment you use using `which python`.

Then **outside** the LCG environment make the virtual environment using this binary:

```shell
/cvmfs/sft.cern.ch/lcg/views/LCG_104b/x86_64-el9-gcc13-opt/bin/python3 -m venv act_venv
```

In the newly created environment install [aCT](https://github.com/ARCControlTower/aCT)

```shell
source act_venv/bin/activate
pip install "git+https://github.com/ARCControlTower/aCT.git@test#subdirectory=src/act/client/aCT-client"
```

At this point you are ready to use aCT.

### Commands

The command `act` is available in `PATH` as the virtual environment is activated. If set in config, it is activated automatically.

Grid proxy is required for all commands. You propagate it to the system using `act proxy`.

Most commands accept either job ID using `-i <ID>` or a full list is toggled using `-a` and can be filtered by job name using `-n <NAME>` (partial match is also available). Please consult the help for each command.

The following commands are useful:

- `act stat` - list all jobs and their statuses
   A less verbose column list is `act stat -a --client id,jobname --arc State,arcstate`
- `act cat` - show job log (works also while job is running)
- `act kill` - kill selected jobs
- `act clean` - clean selected jobs, mainly used after killing
- `act resub` - resubmit selected jobs if failed due to a glitch
- `act get --noclean` - get the output of selected jobs without cleaning the job

## [HTCondor](https://batchdocs.web.cern.ch/index.html)

Introduction to using HTCondor ca be found [here](https://indico.cern.ch/event/611296/contributions/2604376/attachments/1471164/2276521/TannenbaumT_UserTutorial.pdf).

Log into lxplus:
```shell
ssh <name>@lxplus.cern.ch
```

Setup python with custom `venv`:
```shell
export PYTHONPATH=/eos/user/j/jgavrano/F9ML_venv/lib/python3.9/site-packages/:$PYTHONPATH
```
or use LCG:
```shell
setupATLAS
lsetup "views LCG_105b x86_64-el9-gcc13-opt"
```

Submit job with `htcondor_submit`:
```shell
python3 ml/submit/htcondor_submit.py --main <script_name>.py --jobflavour espresso
```

Allowed arguments are:
- `main` - name of `main` script to run
- `tag` - arbitrary string tag
- `dry_run` - if True do not submit and just make `.job` and `.sh` scripts
- `environment` - `lcg`, `venv` or `local` (for testing)
- `universe` - should be `vanilla`
- `cpu` - number of cpu cores
- `gpu` - number of gpus
- `memory` - used memory
- `jobflavour` - maximum runtime of a job should be set:
    - espresso     = 20 minutes
    - microcentury = 1 hour
    - longlunch    = 2 hours
    - workday      = 8 hours
    - tomorrow     = 1 day
    - testmatch    = 3 days
    - nextweek     = 1 week
- `requirements` - OS to use (Alma or CentOS)
- `runtime` - alternative to jobflavour (in seconds)

### Monitoring

You can see the job and its current state using:
```shell
condor_q -nobatch
```

or:
```shell
condor_wait -status condor/batch_logs/<log_name>.log 
```

To remove a job use:
```shell
condor_rm <batch_name>
```

### Setting up `venv`

Since we want custom python packages and installing on `afs` is not recommended (because no space) we will use `eos`:
```shell
cd /eos/user/j/jgavrano
```

Source an LCG release to use as base:
```shell
setupATLAS
lsetup "views LCG_105b x86_64-el9-gcc13-opt"
```

Setup `venv` and install required packages from `requirements`:
```shell
PYTHONUSERBASE=/eos/user/j/jgavrano/F9ML_venv/ pip3 install --user --no-cache-dir -r requirements.txt
```

Test with libraries in `eos`:
```shell
PYTHONPATH=/eos/user/j/jgavrano/F9ML_venv/lib/python3.9/site-packages/:$PYTHONPATH python3 <script_name>.py
```
