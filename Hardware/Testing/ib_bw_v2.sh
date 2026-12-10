#!/bin/bash

DURATION=1800
INTERVAL=600
BASE_PORT=18515

mkdir -p logs

echo -n "How many pairs to run? "
read NUM_PAIRS

declare -a SERVER_DEVS
declare -a CLIENT_DEVS

for ((i=0; i<NUM_PAIRS; i++)); do
    echo
    echo "Pair $((i+1))"
    read -p "  Server NIC: " server
    read -p "  Client NIC: " client

    SERVER_DEVS+=("$server")
    CLIENT_DEVS+=("$client")
done

collect_telemetry() {
    local logfile="$1"
    local server_dev="$2"
    local client_dev="$3"

    while true; do
        {
            echo
            echo "=================================================="
            echo "Telemetry Timestamp: $(date)"
            echo "=================================================="

            echo
            echo "===== IPMI SDR ====="
            sudo ipmitool sdr list

            echo
            echo "===== TEMP $server_dev ====="
            mget_temp -d "$server_dev"

            echo
            echo "===== TEMP $client_dev ====="
            mget_temp -d "$client_dev"

            echo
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
        echo "=================================================="
        echo "Pair      : ${server_dev} <-> ${client_dev}"
        echo "Port      : ${port}"
        echo "Duration  : ${DURATION} seconds"
        echo "Start Time: $(date)"
        echo "=================================================="
        echo
    } > "$logfile"

    collect_telemetry "$logfile" "$server_dev" "$client_dev" &
    MONITOR_PID=$!

    ib_write_bw \
        --ib-dev="$server_dev" \
        --ib-port=1 \
        --port="$port" \
        --CPU-freq \
        --bidirectional \
        --duration="$DURATION" \
        --report_gbits \
        > "${logfile}.server" 2>&1 &

    SERVER_PID=$!

    sleep 3

    ib_write_bw \
        --ib-dev="$client_dev" \
        --ib-port=1 \
        --port="$port" \
        --CPU-freq \
        --bidirectional \
        --duration="$DURATION" \
        --report_gbits \
        127.0.0.1 \
        > "${logfile}.client" 2>&1

    wait $SERVER_PID

    kill $MONITOR_PID 2>/dev/null
    wait $MONITOR_PID 2>/dev/null

    {
        echo
        echo "=================================================="
        echo "SERVER OUTPUT ($server_dev)"
        echo "=================================================="
        cat "${logfile}.server"

        echo
        echo "=================================================="
        echo "CLIENT OUTPUT ($client_dev)"
        echo "=================================================="
        cat "${logfile}.client"

        echo
        echo "=================================================="
        echo "End Time: $(date)"
        echo "=================================================="
    } >> "$logfile"

    rm -f "${logfile}.server" "${logfile}.client"

    echo "Completed ${server_dev} <-> ${client_dev}"
}

echo
echo "Starting ${NUM_PAIRS} pair(s)..."

for ((i=0; i<NUM_PAIRS; i++)); do
    run_pair "$i" &
done

wait

echo
echo "=================================================="
echo "All tests completed."
echo "Logs are located under ./logs/"
echo "=================================================="
