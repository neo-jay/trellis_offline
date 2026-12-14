#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mode="${1:-}"
case "$mode" in
    --setup|--offline|--current) shift ;;
    *) mode=run ;;
esac
python_bin="$root/.venv/bin/python"
if [[ "$mode" == --current ]]; then
    python_bin="${PYTHON:-python3}"
elif [[ "$mode" == --setup || "$mode" == --offline ]]; then
    if [[ ! -x "$python_bin" ]]; then
        "${PYTHON:-python3.10}" -m venv "$root/.venv"
    fi
    if [[ "$mode" == --offline ]]; then
        : "${WHEELHOUSE:?Set WHEELHOUSE to a local package directory}"
        "$python_bin" -m pip install --timeout 90 --no-index --find-links "$WHEELHOUSE" -r "$root/requirements-standalone.txt"
    else
        "$python_bin" -m pip install --timeout 90 -r "$root/requirements-standalone.txt"
    fi
    "$python_bin" -m pip check
fi

dest="$root/source/SAT2LoD2"
if [[ ! -d "$dest" && "$mode" == --setup ]]; then
    (
        revision=dc85a9785713e7fe411f71514c4fc17ba6c9fd00
        tmp="$(mktemp -d "$root/source/.fetch-XXXXXXXX")"
        trap 'rm -rf -- "$tmp"' EXIT
        mkdir "$tmp/code"
        while read -r checksum name; do
            curl --fail --silent --show-error --location --retry 3 --connect-timeout 15 --max-time 90 \
                "https://raw.githubusercontent.com/GDAOSU/LOD2BuildingModel/$revision/$name" -o "$tmp/$name"
            echo "$checksum  $tmp/$name" | sha256sum --check --status
        done < "$root/upstream.sha256"
        mv -T "$tmp" "$dest"
    )
fi
if ! (cd "$dest" && sha256sum --quiet --check "$root/upstream.sha256"); then
    echo "Missing or mismatched upstream files. See source/README.md" >&2
    exit 4
fi
if [[ $# == 0 ]]; then
    echo "Supply --dom, --dsm and --output-dir or use --demo DIRECTORY." >&2
    exit 2
fi
if [[ "$1" == --demo ]]; then
    exec "$python_bin" "$root/verify_demo.py" "${2:?Provide a new demo directory}"
fi
exec "$python_bin" "$root/dom_dsm_reconstruct_cli.py" --scene "$@"
