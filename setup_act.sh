#!/bin/bash

source act_venv/bin/activate
export PYTHONPATH=.

alias arc_submit="python3 columnar/submit/arc_submit.py"
alias arc_get="python3 columnar/submit/arc_get.py"
alias arc_merge="python3 columnar/submit/arc_merge.py"
alias arc_monitor="python3 columnar/submit/arc_monitor.py"
