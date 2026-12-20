#!/usr/bin/env bash
# Build both portable x86-64 folders on Linux. Run with --reuse-runtime to refresh app files only.
set -euo pipefail
cd "$(dirname "$0")/.."
for demo in docs/media/{arrow,lab,collision}.mp4; do
  if [[ ! -s "$demo" ]] || grep -aq '^version https://git-lfs.github.com/spec/v1$' "$demo"; then
    echo "Missing video data for $demo. Install Git LFS and run git lfs pull before building." >&2
    exit 1
  fi
done
mkdir -p build/{linux,windows}
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT
rsvg-convert --width 4096 assets/tello-pad.svg -o assets/tello-pad.png
case ${1:-all} in
  linux|windows) targets=("$1"); shift ;;
  all) targets=(linux windows); if (( $# )); then shift; fi ;;
  --reuse-runtime) targets=(linux windows) ;;
  *) echo "Usage: tools/build.sh [linux|windows|all] [--reuse-runtime]" >&2; exit 2 ;;
esac
[[ $# == 0 || ( $# == 1 && $1 == --reuse-runtime ) ]] || exit 2
for os in "${targets[@]}"; do
  dest="build/$os"
  if [[ ${1:-} != --reuse-runtime ]]; then
    if [[ $os == linux ]]; then
      target=linux-x86_64-gnu
      site=lib/python3.10/site-packages
      platform=x86_64-manylinux_2_34
    else
      target=windows-x86_64-none
      site=Lib/site-packages
      platform=windows
    fi
    key="cpython-3.10.22-$target"
    uv python install --install-dir "$temp/$os" --no-bin "$key"
    folder="$temp/$os/$key"
    if [[ $os == windows ]]; then rm -f "$folder/python"; fi
    uv pip install --target "$folder/$site" --python-version 3.10 --python-platform "$platform" --only-binary :all: -r requirements.txt
    rm -rf "$dest/runtime"
    mv "$folder" "$dest/runtime"
  fi
  test -d "$dest/runtime"
  rm -rf "$dest/src" "$dest/assets"
  mkdir -p "$dest"/{src,assets,docs/media}
  cp docs/media/* "$dest/docs/media/"
  cp src/*.py src/checkmark.svg "$dest/src/"
  # Compile against each target's own CPython and NumPy headers.
  # Keep strict operation ordering for comparisons with the NumPy path.
  flags=(-std=c11 -O3 -shared -ffp-contract=off -fno-math-errno -fno-trapping-math)
  if [[ $os == linux ]] && command -v cc >/dev/null; then
    cc "${flags[@]}" -fPIC -I"$dest/runtime/include/python3.10" \
      -I"$dest/runtime/lib/python3.10/site-packages/numpy/_core/include" \
      src/lab_kernels.c -lm -o "$dest/src/_tello_kernels.so"
  elif [[ $os == windows ]] && command -v zig >/dev/null; then
    zig cc -target x86_64-windows-gnu "${flags[@]}" -s -I"$dest/runtime/include" \
      -I"$dest/runtime/Lib/site-packages/numpy/_core/include" \
      src/lab_kernels.c "$dest/runtime/libs/python310.lib" -o "$dest/src/_tello_kernels.pyd"
  else
    echo "$os: using portable NumPy kernels (install cc for Linux or Zig for Windows)"
  fi
  cp assets/tello-pad.png "$dest/assets/"
  cp README.md BUILD.md requirements.txt "$dest/"
  if [[ $os == linux ]]; then
    cp tools/tello-sim build/linux/
    if [[ ${NO_ARCHIVES:-0} != 1 ]]; then
      (cd build/linux && tar -czf "$temp/linux.tar.gz" tello-sim assets runtime src docs/media README.md BUILD.md requirements.txt)
      mv "$temp/linux.tar.gz" build/tello-simulator-linux-x64.tar.gz
    fi
    continue
  fi
  clang --target=x86_64-pc-windows-msvc -O2 -ffreestanding -fno-stack-protector -c tools/windows.c -o "$temp/start.obj"
  printf 'LIBRARY KERNEL32.dll\nEXPORTS\nGetModuleFileNameW\nGetCommandLineW\nCreateProcessW\nWaitForSingleObject\nGetExitCodeProcess\nExitProcess\n' > "$temp/kernel.def"
  llvm-dlltool -m i386:x86-64 -d "$temp/kernel.def" -l "$temp/kernel.lib"
  lld-link /entry:start /subsystem:console /nodefaultlib /out:build/windows/TelloSimulator.exe "$temp/start.obj" "$temp/kernel.lib"
  if [[ ${NO_ARCHIVES:-0} != 1 ]]; then
    (cd build/windows && zip -qr "$temp/windows.zip" TelloSimulator.exe assets runtime src docs/media README.md BUILD.md requirements.txt && mv "$temp/windows.zip" ../tello-simulator-windows-x64.zip)
  fi
done
if [[ ${NO_ARCHIVES:-0} != 1 ]]; then
  (cd build && shopt -s nullglob && sha256sum tello-simulator-*.tar.gz tello-simulator-*.zip > SHA256SUMS)
fi
