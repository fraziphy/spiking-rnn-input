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
G16=(0 0.1 0.2 0.4 0.6 0.8 1 1.2 1.4 1.6 1.8 2 3 4 5 6)
G14=(0 0.1 0.14 0.2 0.3 0.4 0.5 1 1.5 1.7 2 3 5 10)
G16_HeatMap=(0.1 0.15 0.2 0.3 0.4 0.6 0.8 1.2 1.7 2.4 3.4 5 7 10 14 20)

# frequency sets: SET_F[number] = frequencies (Hz), SET_ID[number] = seed id.
# The order of the frequencies matters: phases are drawn in that order.
# broadband sets
SET_F[1]=4,8,12,16,20,24,28,32,36,40,44,48,52;        SET_ID[1]=0
SET_F[2]=55,6,38,24,40,11,20,18,41,4,7,17,25,37,29;   SET_ID[2]=0
SET_F[3]=7,12,19,41,26,45,42,9,46,28;                 SET_ID[3]=0
SET_F[4]=16,4,12,8,15;                                SET_ID[4]=0
# slow inputs
SET_F[10]=16,12,24;  SET_ID[10]=0;      SET_F[11]=20,28,4;   SET_ID[11]=1
SET_F[12]=12,20,8;   SET_ID[12]=2;      SET_F[13]=16,28,12;  SET_ID[13]=3
SET_F[14]=20,28,24;  SET_ID[14]=4;      SET_F[15]=12,28,4;   SET_ID[15]=6
SET_F[16]=8,12,24;   SET_ID[16]=7;      SET_F[17]=16,8,4;    SET_ID[17]=19
SET_F[18]=24,4,16;   SET_ID[18]=21;     SET_F[19]=28,8,16;   SET_ID[19]=24
SET_F[20]=4,8,24;    SET_ID[20]=34;     SET_F[21]=24,20,12;  SET_ID[21]=38
SET_F[22]=8,28,12;   SET_ID[22]=42;     SET_F[23]=8,16,28;   SET_ID[23]=48
SET_F[24]=20,28,24;  SET_ID[24]=55;     SET_F[25]=8,4,16;    SET_ID[25]=106
SET_F[26]=20,28,4;   SET_ID[26]=115;    SET_F[27]=24,16,12;  SET_ID[27]=154
SET_F[28]=8,24,4;    SET_ID[28]=201;    SET_F[29]=8,4,12;    SET_ID[29]=210
# fast inputs
SET_F[30]=54,66,58;  SET_ID[30]=0;      SET_F[31]=62,50,54;  SET_ID[31]=1
SET_F[32]=50,58,70;  SET_ID[32]=2;      SET_F[33]=58,66,54;  SET_ID[33]=3
SET_F[34]=62,50,66;  SET_ID[34]=4;      SET_F[35]=66,62,70;  SET_ID[35]=5
SET_F[36]=58,70,62;  SET_ID[36]=11;     SET_F[37]=50,62,54;  SET_ID[37]=13
SET_F[38]=54,62,50;  SET_ID[38]=15;     SET_F[39]=70,66,54;  SET_ID[39]=29
SET_F[40]=70,50,66;  SET_ID[40]=31;     SET_F[41]=62,70,50;  SET_ID[41]=34
SET_F[42]=58,54,66;  SET_ID[42]=37;     SET_F[43]=50,70,54;  SET_ID[43]=50
SET_F[44]=58,66,54;  SET_ID[44]=68;     SET_F[45]=50,62,66;  SET_ID[45]=84
SET_F[46]=62,70,54;  SET_ID[46]=183;    SET_F[47]=58,54,66;  SET_ID[47]=452
SET_F[48]=70,58,50;  SET_ID[48]=903;    SET_F[49]=66,62,58;  SET_ID[49]=2989
# slow targets
SET_F[50]=20,12,16;  SET_ID[50]=0;      SET_F[51]=20,24,4;   SET_ID[51]=1
SET_F[52]=28,16,24;  SET_ID[52]=5;      SET_F[53]=28,8,4;    SET_ID[53]=7
SET_F[54]=4,12,24;   SET_ID[54]=11;     SET_F[55]=28,16,8;   SET_ID[55]=16
SET_F[56]=4,28,16;   SET_ID[56]=17;     SET_F[57]=24,28,8;   SET_ID[57]=19
SET_F[58]=20,12,16;  SET_ID[58]=21;     SET_F[59]=12,8,20;   SET_ID[59]=25
# fast targets
SET_F[70]=58,50,70;  SET_ID[70]=0;      SET_F[71]=66,70,58;  SET_ID[71]=1
SET_F[72]=62,50,66;  SET_ID[72]=7;      SET_F[73]=62,50,66;  SET_ID[73]=8
SET_F[74]=50,54,70;  SET_ID[74]=9;      SET_F[75]=54,62,70;  SET_ID[75]=15
SET_F[76]=58,66,54;  SET_ID[76]=28;     SET_F[77]=70,58,50;  SET_ID[77]=32
SET_F[78]=62,50,54;  SET_ID[78]=34;     SET_F[79]=66,62,54;  SET_ID[79]=61


# # slow inputs (4-28 Hz)
# SET_F[10]=12,20,8;   SET_ID[10]=13;      SET_F[11]=4,12,24;   SET_ID[11]=23
# SET_F[12]=4,8,16;    SET_ID[12]=34;      SET_F[13]=24,16,28;  SET_ID[13]=30
# SET_F[14]=16,20,24;  SET_ID[14]=4;       SET_F[15]=20,16,12;  SET_ID[15]=14
# SET_F[16]=20,24,28;  SET_ID[16]=34;      SET_F[17]=8,4,20;    SET_ID[17]=24
# SET_F[18]=28,8,24;   SET_ID[18]=16;      SET_F[19]=8,20,24;   SET_ID[19]=28
# SET_F[20]=28,12,16;  SET_ID[20]=24;      SET_F[21]=12,16,4;   SET_ID[21]=21
# SET_F[22]=8,16,12;   SET_ID[22]=10;      SET_F[23]=28,12,20;  SET_ID[23]=4
# SET_F[24]=4,16,20;   SET_ID[24]=20;      SET_F[25]=4,28,8;    SET_ID[25]=14
# SET_F[26]=20,28,4;   SET_ID[26]=39;      SET_F[27]=24,8,12;   SET_ID[27]=22
# SET_F[28]=28,4,24;   SET_ID[28]=2;       SET_F[29]=8,16,28;   SET_ID[29]=22
# # fast inputs (40-60 Hz)
# SET_F[30]=44,48,40;  SET_ID[30]=9;       SET_F[31]=52,44,40;  SET_ID[31]=15
# SET_F[32]=56,40,44;  SET_ID[32]=3;       SET_F[33]=60,44,40;  SET_ID[33]=13
# SET_F[34]=48,40,52;  SET_ID[34]=1;       SET_F[35]=40,56,48;  SET_ID[35]=23
# SET_F[36]=48,40,60;  SET_ID[36]=31;      SET_F[37]=56,40,52;  SET_ID[37]=16
# SET_F[38]=52,60,40;  SET_ID[38]=21;      SET_F[39]=60,40,56;  SET_ID[39]=17
# SET_F[40]=44,52,48;  SET_ID[40]=22;      SET_F[41]=48,56,44;  SET_ID[41]=15
# SET_F[42]=44,60,48;  SET_ID[42]=10;      SET_F[43]=56,52,44;  SET_ID[43]=21
# SET_F[44]=52,60,44;  SET_ID[44]=22;      SET_F[45]=56,44,60;  SET_ID[45]=4
# SET_F[46]=56,48,52;  SET_ID[46]=25;      SET_F[47]=60,48,52;  SET_ID[47]=37
# SET_F[48]=56,48,60;  SET_ID[48]=22;      SET_F[49]=56,52,60;  SET_ID[49]=7
# # slow targets for input 16
# SET_F[50]=4,8,16;    SET_ID[50]=0;       SET_F[51]=28,20,12;  SET_ID[51]=21
# SET_F[52]=8,16,12;   SET_ID[52]=5;       SET_F[53]=4,12,16;   SET_ID[53]=4
# SET_F[54]=4,20,8;    SET_ID[54]=12;      SET_F[55]=16,20,24;  SET_ID[55]=28
# SET_F[56]=20,12,8;   SET_ID[56]=0;       SET_F[57]=28,16,24;  SET_ID[57]=35
# SET_F[58]=4,28,24;   SET_ID[58]=17;      SET_F[59]=24,12,4;   SET_ID[59]=15
# # slow targets for input 26
# SET_F[60]=8,12,16;   SET_ID[60]=0;       SET_F[61]=24,4,28;   SET_ID[61]=36
# SET_F[62]=20,24,28;  SET_ID[62]=9;       SET_F[63]=16,4,12;   SET_ID[63]=32
# SET_F[64]=8,12,20;   SET_ID[64]=21;      SET_F[65]=8,24,20;   SET_ID[65]=32
# SET_F[66]=16,8,4;    SET_ID[66]=10;      SET_F[67]=12,24,8;   SET_ID[67]=0
# SET_F[68]=16,20,4;   SET_ID[68]=39;      SET_F[69]=8,4,28;    SET_ID[69]=37
# # fast targets for input 48
# SET_F[70]=40,44,52;  SET_ID[70]=0;       SET_F[71]=52,60,44;  SET_ID[71]=3
# SET_F[72]=44,40,60;  SET_ID[72]=39;      SET_F[73]=52,48,56;  SET_ID[73]=38
# SET_F[74]=60,52,48;  SET_ID[74]=20;      SET_F[75]=60,56,52;  SET_ID[75]=2
# SET_F[76]=56,44,40;  SET_ID[76]=13;      SET_F[77]=56,40,52;  SET_ID[77]=13
# SET_F[78]=48,56,44;  SET_ID[78]=33;      SET_F[79]=40,60,48;  SET_ID[79]=21
# # fast targets for input 33
# SET_F[80]=48,52,56;  SET_ID[80]=0;       SET_F[81]=48,60,52;  SET_ID[81]=15
# SET_F[82]=40,44,56;  SET_ID[82]=19;      SET_F[83]=60,40,56;  SET_ID[83]=16
# SET_F[84]=44,60,48;  SET_ID[84]=12;      SET_F[85]=44,60,56;  SET_ID[85]=14
# SET_F[86]=60,44,52;  SET_ID[86]=20;      SET_F[87]=52,56,40;  SET_ID[87]=5
# SET_F[88]=52,40,44;  SET_ID[88]=2;       SET_F[89]=48,40,44;  SET_ID[89]=8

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
