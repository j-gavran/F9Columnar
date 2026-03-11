export OMP_NUM_THREADS=$THREAD_COUNT
export OPENBLAS_NUM_THREADS=$THREAD_COUNT
export MKL_NUM_THREADS=$THREAD_COUNT
export NUMEXPR_NUM_THREADS=$THREAD_COUNT

export CURRENT_DIR=$(pwd)

START_TIME=$(date -u +%s)

echo "Input files:"
ls -a
echo

echo "Extracting code..."
tar -xf $TAR_NAME
cd $CODE_FOLDER

echo "Activating virtual environment..."
source /app/.venv/bin/activate

echo "Installing F9Columnar..."
uv pip install ./F9Columnar --no-deps --no-cache --target=$CURRENT_DIR/site-packages

echo "Installing external analysis..."
uv pip install . --no-deps --no-cache --target=$CURRENT_DIR/site-packages

export PYTHONPATH=$CURRENT_DIR/site-packages:$PYTHONPATH

echo "Running..."
python -m f9columnar.submit.act_run --job_name $JOB_NAME --data_dir $CURRENT_DIR --save_path $CURRENT_DIR/out --cut_flow $CUT_FLOW

echo "Done running!"
cd ..

echo "Files in current directory:"
ls -lh
echo

echo "Creating output archive..."
tar -czf out.tar.gz out/

echo "Output files:"
ls -lh out/
ls -lh out.tar.gz
echo

END_TIME=$(date -u +%s)
ELAPSED=$(($END_TIME - $START_TIME))
echo "Total execution time: $ELAPSED seconds."
echo "Finished!"
