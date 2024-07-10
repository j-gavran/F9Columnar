import argparse
from pathlib import Path

from columnar.submit.htcondor_handler import CondorHandler
from columnar.utils.loggers import setup_logger

setup_logger()

# Set up argument parser
parser = argparse.ArgumentParser(description="Submit batch jobs to HTCondor.")
parser.add_argument(
    "-m",
    "--main",
    required=True,
    type=Path,
    help="Main file for job.",
)
parser.add_argument(
    "-t",
    "--tag",
    default="Analysis_job",
    type=str,
    help="Tag for job to be submitted.",
)
parser.add_argument(
    "--dry_run",
    default=False,
    type=bool,
    help="Flag for dry run.",
)
parser.add_argument(
    "-e",
    "--environment",
    default="venv",
    type=str,
    choices=["lcg", "venv", "local"],
    help="Environment for job to be submitted.",
)

# HTCondor options
parser.add_argument(
    "--universe",
    default="vanilla",
    type=str,
    help="Universe for job to be submitted.",
)
parser.add_argument(
    "--cpu",
    default=1,
    type=int,
    help="Number of CPUs for job to be submitted.",
)
parser.add_argument(
    "--gpu",
    default=None,
    type=int,
    help="Number of GPUs for job to be submitted.",
)
parser.add_argument(
    "--memory",
    default=2000,
    type=int,
    help="Memory in MiB for job to be submitted.",
)
parser.add_argument(
    "-f",
    "--jobflavour",
    default=None,
    choices=["espresso", "microcentury", "longlunch", "workday", "tomorrow", "testmatch", "nextweek"],
    type=str,
    help="Job flavour for job to be submitted.",
)
parser.add_argument(
    "--runtime",
    default=None,
    type=int,
    help="Runtime in seconds for job to be submitted.",
)
parser.add_argument(
    "--requirements",
    default="AlmaLinux9",
    type=str,
    choices=["AlmaLinux9", "CentOS7"],
    help="Requirements for OS.",
)

args = parser.parse_args()

# Define directories
batch_dir = Path.cwd() / "condor"
batch_path = batch_dir / "batch"
log_path = batch_dir / "batch_logs"

for directory in [batch_path, log_path]:
    directory.mkdir(parents=True, exist_ok=True)

# Set up HTCondor options
job_basedir = Path(__file__).resolve().parent.parent.parent

handler = CondorHandler(str(batch_path), str(log_path), str(job_basedir))

# HTCondor options
handler["universe"] = args.universe
handler["cpu"] = args.cpu
handler["memory"] = args.memory
handler["jobflavour"] = args.jobflavour
handler["requirements"] = f'OpSysAndVer == "{args.requirements}"'

if args.gpu:
    handler["gpu"] = args.gpu

if args.jobflavour is None and args.runtime is None:
    raise ValueError("Specify job flavour or run time!")

if args.jobflavour:
    handler["jobflavour"] = args.jobflavour

if args.runtime:
    handler["runtime"] = args.runtime

# Construct and submit the job command
command = "cd ${BASEDIR} && export OMP_NUM_THREADS=1 && "

# Run with LCG environment
if args.environment == "lcg":
    command += "export ATLAS_LOCAL_ROOT_BASE=/cvmfs/atlas.cern.ch/repo/ATLASLocalRootBase && "
    command += "source ${ATLAS_LOCAL_ROOT_BASE}/user/atlasLocalSetup.sh && "
    command += 'lsetup "views LCG_105b x86_64-el9-gcc13-opt" && '

# Run with venv environment
if args.environment == "venv":
    command += "export PYTHONPATH=/eos/user/j/jgavrano/F9ML_venv/lib/python3.9/site-packages/:$PYTHONPATH && "

command += (
    'echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}" && '
    "cat /proc/cpuinfo | awk '/^processor/{print $3}' | tail -1 && "
    "cd ${BASEDIR} && pwd && "
    f"python3 {args.main.resolve()}"
)

if args.dry_run:
    handler.activate_testmode()

handler.send_job(command, args.tag)
