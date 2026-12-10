#!/bin/bash

DURATION=1800
SERVER_IP=127.0.0.1

declare -a SERVER_DEVS
declare -a CLIENT_DEVS

echo "Enter NIC pairs (one pair per line)."
echo "Example:"
echo "mlx5_11 mlx5_14"
echo "mlx5_7  mlx5_9"
echo
echo "Press Ctrl+D when finished."
echo

while read -r server client; do
    [[ -z "$server" || -z "$client" ]] && continue

    SERVER_DEVS+=("$server")
    CLIENT_DEVS+=("$client")
done

NUM_PAIRS=${#SERVER_DEVS[@]}

if [[ $NUM_PAIRS -eq 0 ]]; then
    echo "No valid pairs entered."
    exit 1
fi

mkdir -p logs

run_pair() {
    local idx=$1
    local server_dev=${SERVER_DEVS[$idx]}
    local client_dev=${CLIENT_DEVS[$idx]}

    local logfile="logs/${server_dev}_${client_dev}.log"

    echo "Starting pair: ${server_dev} <-> ${client_dev}"

    (
        ib_write_bw \
            --ib-dev=${server_dev} \
            --ib-port=1 \
            --CPU-freq \
            --bidirectional \
            --duration=${DURATION} \
            --report_gbits \
            > "${logfile}.server" 2>&1 &

        SERVER_PID=$!

        sleep 1

        ib_write_bw \
            --ib-dev=${client_dev} \
            --ib-port=1 \
            --CPU-freq \
            --bidirectional \
            --duration=${DURATION} \
            --report_gbits \
            ${SERVER_IP} \
            > "${logfile}.client" 2>&1

        wait ${SERVER_PID}

        {
            echo "===== SERVER (${server_dev}) ====="
            cat "${logfile}.server"
            echo
            echo "===== CLIENT (${client_dev}) ====="
            cat "${logfile}.client"
        } > "${logfile}"

        rm -f "${logfile}.server" "${logfile}.client"

        echo "Completed: ${server_dev} <-> ${client_dev}"
    ) &
}

for ((i=0; i<NUM_PAIRS; i++)); do
    run_pair "$i"
done

wait

echo
echo "All ${NUM_PAIRS} pairs completed."
echo "Logs saved under logs/"
