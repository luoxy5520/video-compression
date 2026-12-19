set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum -c frozen.sha
for job in 'dev v' 'test v' 'test h'; do
    nohup nice -n 12 ../../.venv/bin/python -u frozen_eval.py $job > "fixed-${job/ /-}.log" 2>&1 </dev/null &
    echo $!
done
