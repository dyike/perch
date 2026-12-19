image=ghcr.io/gufo-org/toolboxes/gufo-runtime:0.43.0
shard=Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
test -r "$PERCH_QWEN4_DIR/$shard" || { echo "Missing $shard" >&2; exit 1; }
if curl -s --max-time 2 http://127.0.0.1:8732/v1/models >/dev/null; then
    echo "Port 8732 already in use. Refusing to benchmark an unknown service." >&2
    exit 1
fi
id=$(podman run -d "${extra[@]}" --network host --device /dev/kfd --device /dev/dri/renderD128 \
    -v "$PERCH_QWEN4_DIR:/model:ro" "$image" gufo serve --host 127.0.0.1 --port 8732 \
    llm --served-model-name qwen4-35b-a3b --model "/model/$shard" --speculative "$mode" --sessions "$sessions" --context "${gufo_context:-16384}" "${draft[@]}")
cleanup() {
    podman logs "$id" >"$out/server.log" 2>&1 || true
    podman rm -f "$id" >/dev/null
}
trap cleanup EXIT
podman inspect --format '{{.ImageName}} {{.Image}}' "$id" | tee "$out/image.txt"
for ((i=0;i<180;i++)); do
    if curl -fs --max-time 2 http://127.0.0.1:8732/v1/models >"$out/models.json"; then break; fi
    if [[ $(podman inspect --format '{{.State.Running}}' "$id") != true ]]; then
        podman logs --tail 20 "$id" >&2
        exit 1
    fi
    sleep 1
done
test -s "$out/models.json" || { echo "Gufo startup timed out" >&2; exit 1; }
