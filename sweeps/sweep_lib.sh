# Shared by the run_*.sh scripts: parameter tables and the functions that run a sweep.
#
# A block of a script sets the arrays NETS, CONNS, GS, I0S (and INPUTS, TARGETS
# where needed) and calls one sweep_* function. The function prints one command
# line per parameter combination and runs NUM_PARALLEL of them at a time.
# DRY_RUN=1 ./run_x.sh prints the command lines instead of running them.

cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON=${PYTHON:-python}

# Everything a run_*.sh script prints also goes to logs/<script name>.log.
if [[ $0 == *.sh && -z ${DRY_RUN:-} ]]; then
    mkdir -p logs
    exec > >(tee -a "logs/$(basename "$0" .sh).log") 2>&1
    echo "=== $(date '+%Y-%m-%d %H:%M:%S') $0 started ==="
fi

# coupling strengths g (nA); the third and tenth values of G14 are sqrt(0.02) and sqrt(3)
G18=(0 0.1 0.2 0.4 0.6 0.8 1 1.2 1.4 1.6 1.8 2 2.5 3 3.5 4 5 6)
G16=(0.1 0.15 0.2 0.3 0.4 0.6 0.8 1.2 1.7 2.4 3.4 5 7 10 14 20)

# Frequency sets (SET_F, SET_ID) and component combinations (COMBO_2/3/5):
# written by sweeps/design_signals.py, which documents how they were chosen.
source "$(dirname "${BASH_SOURCE[0]}")/signals.sh"

# set_specs A NUMBER...: the multicomponent spec of each set, one per line.
# Usage: INPUTS=($(set_specs 0.25 {28..47}))
set_specs() {
    local A=$1 number
    shift
    for number in "$@"; do
        echo "multicomponent:f=${SET_F[$number]},A=$A,id=${SET_ID[$number]}"
    done
}

# component_specs "F1 F2|P1 P2|A1 A2": the sinusoid spec of each component and the
# multicomponent spec of their sum, one per line. Frequencies in Hz, phases in
# units of pi, amplitudes in nA.
component_specs() {
    local freqs phases amps j
    IFS='|' read -r freqs phases amps <<< "$1"
    read -ra freqs <<< "$freqs"
    read -ra phases <<< "$phases"
    read -ra amps <<< "$amps"
    for j in "${!freqs[@]}"; do
        echo "sinusoid:f=${freqs[$j]},A=${amps[$j]},phase=${phases[$j]}"
    done
    (IFS=,; echo "multicomponent:f=${freqs[*]},phase=${phases[*]},A=${amps[*]}")
}

# The network arguments of every combination of NETS, CONNS, GS and I0S, one
# per line; g = 0 is skipped for structured (rank) connectivity.
networks() {
    local net conn g I0
    for net in "${NETS[@]}"; do
        for conn in "${CONNS[@]}"; do
            for g in "${GS[@]}"; do
                [[ $conn == rank* && $g == 0 ]] && continue
                for I0 in "${I0S[@]}"; do
                    echo "--net $net --conn $conn --g $g --I0 $I0"
                done
            done
        done
    done
}

# Runs one job, given as "INDEX<tab>TOTAL<tab>COMMAND LINE", and prints one line
# with its outcome and duration; a failure is also reported as "FAILED: <command line>".
run_job() {
    local index total command mark=✓ start=$SECONDS seconds
    IFS=$'\t' read -r index total command <<< "$1"
    eval "$command" || mark=✗
    seconds=$((SECONDS - start))
    echo "$mark $seconds" >> "$JOB_TIMES"
    echo "[$(date '+%F %T')] $mark Job $index/$total | $((seconds / 60))m $((seconds % 60))s | ${command:0:160}"
    [[ $mark == ✓ ]] || echo "FAILED: $command" >&2
}
export -f run_job

# Runs the command lines read from standard input, NUM_PARALLEL at a time, and
# prints a summary: jobs that succeeded and failed, and how long they took.
run_parallel() {
    local jobs i start=$SECONDS
    if [[ -n ${DRY_RUN:-} ]]; then
        cat
        return
    fi
    mapfile -t jobs
    export JOB_TIMES=$(mktemp)
    echo
    echo "[$(date '+%F %T')] ===== ${FUNCNAME[1]}: ${#jobs[@]} jobs, $NUM_PARALLEL in parallel ====="
    if ((${#jobs[@]} > 0)); then
        for i in "${!jobs[@]}"; do
            printf '%s\t%s\t%s\0' "$((i + 1))" "${#jobs[@]}" "${jobs[$i]}"
        done | xargs -0 -n 1 -P "$NUM_PARALLEL" bash -c 'run_job "$1"' _
    fi
    awk -v total="${#jobs[@]}" -v minutes="$(((SECONDS - start) / 60))" -v now="$(date '+%F %T')" '
        { n++; sum += $2; if ($1 == "✓") ok++
          if (n == 1 || $2 < min) min = $2
          if ($2 > max) max = $2 }
        END { printf "[%s] ===== done in %dm: ✓%d ✗%d / %d | per job: mean %ds, min %ds, max %ds =====\n",
                     now, minutes, ok, n - ok, total, (n ? sum / n : 0), min, max }' "$JOB_TIMES"
    rm -f "$JOB_TIMES"
}

# sweep_spontaneous [OPTIONS]: simulate_spontaneous.py for every network.
sweep_spontaneous() {
    local network
    networks | while read -r network; do
        echo "$PYTHON simulate_spontaneous.py $network $*"
    done | run_parallel
}

# sweep_transients: simulate_transient.py for every network.
sweep_transients() {
    local network
    networks | while read -r network; do
        echo "$PYTHON simulate_transient.py $network"
    done | run_parallel
}

# sweep_evoked [OPTIONS]: simulate_evoked.py for every network and every input.
sweep_evoked() {
    local network input
    networks | while read -r network; do
        for input in "${INPUTS[@]}"; do
            echo "$PYTHON simulate_evoked.py $network --input $input $*"
        done
    done | run_parallel
}

# sweep_decode: decode.py for every network, input and target.
# The target "same" stands for the input (encoding).
sweep_decode() {
    local network input target
    networks | while read -r network; do
        for input in "${INPUTS[@]}"; do
            for target in "${TARGETS[@]}"; do
                [[ $target == same ]] && target=$input
                echo "$PYTHON decode.py $network --input $input --target $target"
            done
        done
    done | run_parallel
}

# sweep_evoked_decode: for every network and input, one job that simulates,
# decodes every target and then deletes the spikes.
sweep_evoked_decode() {
    local network input target line
    networks | while read -r network; do
        for input in "${INPUTS[@]}"; do
            line="$PYTHON simulate_evoked.py $network --input $input"
            for target in "${TARGETS[@]}"; do
                [[ $target == same ]] && target=$input
                line+=" && $PYTHON decode.py $network --input $input --target $target"
            done
            echo "$line --delete_spikes"
        done
    done | run_parallel
}


# sweep_decode_outputs A OPTIONS...: decode_outputs.py for every network and every set number of
# INPUT_SETS, at input amplitude A. One job reads the spikes of an input once and decodes all
# the outputs chosen by OPTIONS (--encoding, --matched R:N, --ordinary; see decode_outputs.py).
# Paste this function at the end of sweeps/sweep_lib.sh.
sweep_decode_outputs() {
    local A=$1 network number
    shift
    networks | while read -r network; do
        for number in "${INPUT_SETS[@]}"; do
            echo "$PYTHON decode_outputs.py $network --input $(set_specs "$A" "$number") --set $number $*"
        done
    done | run_parallel
}
