#!/bin/bash

DURATION=1800
INTERVAL=600
BASE_PORT=18515

declare -a SERVER_DEVS
declare -a CLIENT_DEVS

echo "Enter NIC pairs:"
echo "mlx5_11 mlx5_14"
echo "mlx5_7  mlx5_9"
echo "Ctrl+D when done"

while read -r server client; do
    [[ -z "$server" || -z "$client" ]] && continue
    SERVER_DEVS+=("$server")
    CLIENT_DEVS+=("$client")
done

mkdir -p logs

collect_telemetry() {
    local logfile=$1
    local server_dev=$2
    local client_dev=$3

    while true; do
        {
            echo
            echo "================================================="
            echo "Telemetry Time: $(date)"
            echo "================================================="

            echo
            echo "===== IPMI SDR ====="
            sudo ipmitool sdr list

            echo
            echo "===== ${server_dev} TEMP ====="
            mget_temp -d "$server_dev"

            echo
            echo "===== ${client_dev} TEMP ====="
            mget_temp -d "$client_dev"

        } >> "$logfile" 2>&1

        sleep $INTERVAL
    done
}

run_pair() {

    local idx=$1
    local server_dev=${SERVER_DEVS[$idx]}
    local client_dev=${CLIENT_DEVS[$idx]}
    local port=$((BASE_PORT + idx))

    local logfile="logs/${server_dev}_${client_dev}.log"

    {
        echo "Pair      : ${server_dev} <-> ${client_dev}"
        echo "Port      : ${port}"
        echo "Start     : $(date)"
        echo
    } > "$logfile"

    collect_telemetry "$logfile" "$server_dev" "$client_dev" &
    MON_PID=$!

    ib_write_bw \
        --ib-dev="$server_dev" \
        --ib-port=1 \
        --port=$port \
        --CPU-freq \
        --bidirectional \
        --duration=$DURATION \
        --report_gbits \
        > "${logfile}.server" 2>&1 &

    SERVER_PID=$!

    sleep 3

    ib_write_bw \
        --ib-dev="$client_dev" \
        --ib-port=1 \
        --port=$port \
        --CPU-freq \
        --bidirectional \
        --duration=$DURATION \
        --report_gbits \
        127.0.0.1 \
        > "${logfile}.client" 2>&1

    wait $SERVER_PID

    kill $MON_PID 2>/dev/null
    wait $MON_PID 2>/dev/null

    {
        echo
        echo "===== SERVER OUTPUT ====="
        cat "${logfile}.server"

        echo
        echo "===== CLIENT OUTPUT ====="
        cat "${logfile}.client"

        echo
        echo "End Time : $(date)"
    } >> "$logfile"

    rm -f "${logfile}.server" "${logfile}.client"
}

for ((i=0; i<${#SERVER_DEVS[@]}; i++)); do
    run_pair "$i" &
done

wait

echo "Completed."
