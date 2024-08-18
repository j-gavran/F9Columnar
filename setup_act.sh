#!/bin/bash

source act_venv/bin/activate
export PYTHONPATH=.

alias act_submit="python3 columnar/submit/act_submit.py"
alias act_get="python3 columnar/submit/act_get.py"
alias act_monitor="python3 columnar/submit/act_monitor.py"
