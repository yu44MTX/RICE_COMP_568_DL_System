#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NVCC_BIN="${NVCC:-nvcc}"
ARCH_FLAG="${ARCH:--arch=sm_80}"

# Small but fairly complete sweep.
# CONFIG_LIST format: "M,K,N;M,K,N;..."
CONFIG_LIST="${CONFIG_LIST:-256,256,32;256,256,64;512,512,64}"
DENSITY_LIST="${DENSITY_LIST:-0.002 0.005 0.01 0.02}"

OUT_DIR="${OUT_DIR:-${ROOT_DIR}/data}"
mkdir -p "${OUT_DIR}"
CSV_PATH="${OUT_DIR}/$(date +%Y%m%d_%H%M%S)_spmm_sweep.csv"

TMP_DIR="$(mktemp -d)"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

echo "impl,m,k,n,density,nnz,time_ms,gflops,max_error" > "${CSV_PATH}"

compile_variant() {
    local impl="$1"
    local m="$2"
    local k="$3"
    local n="$4"
    local density="$5"
    local src_in src_out bin_out

    if [[ "${impl}" == "baseline" ]]; then
        src_in="${ROOT_DIR}/spmm_baseline.cu"
    else
        src_in="${ROOT_DIR}/spmm_opt.cu"
    fi

    src_out="${TMP_DIR}/${impl}_m${m}_k${k}_n${n}_d${density//./p}.cu"
    bin_out="${TMP_DIR}/${impl}_m${m}_k${k}_n${n}_d${density//./p}"

    awk -v m="${m}" -v k="${k}" -v n="${n}" -v d="${density}" '
    {
        line = $0
        if (line ~ /^[[:space:]]*int M = [0-9]+, K = [0-9]+, N = [0-9]+;/) {
            line = "    int M = " m ", K = " k ", N = " n ";"
        }
        if (line ~ /^[[:space:]]*double density = [0-9.]+;/) {
            line = "    double density = " d ";"
        }
        print line
    }' "${src_in}" > "${src_out}"

    "${NVCC_BIN}" "${ARCH_FLAG}" -O3 -std=c++17 "${src_out}" "${ROOT_DIR}/spmm_ref.cpp" -o "${bin_out}"
    echo "${bin_out}"
}

run_one() {
    local impl="$1"
    local m="$2"
    local k="$3"
    local n="$4"
    local density="$5"
    local binary="$6"

    local start_ns end_ns output nnz max_error kernel_ms time_ms gflops
    start_ns="$(date +%s%N)"
    output="$("${binary}")"
    end_ns="$(date +%s%N)"

    nnz="$(echo "${output}" | sed -nE 's/.*nnz *= *([0-9]+).*/\1/p' | head -n1)"
    max_error="$(echo "${output}" | sed -nE 's/.*Max error = *([0-9eE+.-]+).*/\1/p' | head -n1)"
    kernel_ms="$(echo "${output}" | sed -nE 's/.*Kernel time ms *= *([0-9eE+.-]+).*/\1/p' | head -n1)"

    [[ -z "${nnz}" ]] && nnz="0"
    [[ -z "${max_error}" ]] && max_error="nan"

    if [[ -n "${kernel_ms}" ]]; then
        time_ms="$(awk -v ms="${kernel_ms}" 'BEGIN { printf "%.6f", ms + 0.0 }')"
    else
        time_ms="$(awk -v s="${start_ns}" -v e="${end_ns}" 'BEGIN { printf "%.6f", (e - s) / 1000000.0 }')"
    fi
    gflops="$(awk -v nnz="${nnz}" -v n="${n}" -v ms="${time_ms}" 'BEGIN {
        if (ms <= 0.0 || nnz <= 0) { printf "0.000000"; }
        else { printf "%.6f", (2.0 * nnz * n) / (ms * 1e6); }
    }')"

    echo "${impl},${m},${k},${n},${density},${nnz},${time_ms},${gflops},${max_error}" >> "${CSV_PATH}"
    echo "done: impl=${impl} m=${m} k=${k} n=${n} density=${density} gflops=${gflops} err=${max_error}"
}

IFS=';' read -r -a CONFIGS <<< "${CONFIG_LIST}"
for cfg in "${CONFIGS[@]}"; do
    IFS=',' read -r m k n <<< "${cfg}"
    for density in ${DENSITY_LIST}; do
        echo "=== m=${m} k=${k} n=${n} density=${density} ==="
        baseline_bin="$(compile_variant baseline "${m}" "${k}" "${n}" "${density}")"
        opt_bin="$(compile_variant opt "${m}" "${k}" "${n}" "${density}")"
        run_one baseline "${m}" "${k}" "${n}" "${density}" "${baseline_bin}"
        run_one opt "${m}" "${k}" "${n}" "${density}" "${opt_bin}"
    done
done

echo "Sweep complete."
echo "CSV saved to: ${CSV_PATH}"
echo "Plot with: python3 plot_results.py --csv ${CSV_PATH}"
