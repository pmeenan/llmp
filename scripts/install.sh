#!/bin/sh
# SPDX-FileCopyrightText: 2026 llmpalooza contributors
# SPDX-License-Identifier: Apache-2.0
#
# Install pre-built llmpalooza Linux binaries from GitHub Releases (M3.11).
# No sudo, apt, or system CUDA Toolkit required — only the NVIDIA driver.
#
# Usage:
#   curl -LsSf https://raw.githubusercontent.com/pmeenan/llmp/main/scripts/install.sh | sh
#   curl -LsSf https://raw.githubusercontent.com/pmeenan/llmp/main/scripts/install.sh | sh -s -- --channel stable
#   curl -LsSf https://raw.githubusercontent.com/pmeenan/llmp/main/scripts/install.sh | sh -s -- --version v0.2.0-beta.1

set -eu

REPO="${LLMP_REPO:-pmeenan/llmp}"
VERSION="${LLMP_VERSION:-}"
CHANNEL="${LLMP_CHANNEL:-beta}"
INSTALL_DIR="${LLMP_INSTALL_DIR:-$HOME/.local/share/llmp}"
BIN_DIR="${LLMP_BIN_DIR:-$HOME/.local/bin}"
SKIP_CHECKSUM="${LLMP_SKIP_CHECKSUM:-0}"
DRY_RUN=0

usage() {
    cat <<EOF
Install pre-built llmpalooza Linux binaries from GitHub Releases.

Options:
  --version <tag>       Release tag to install (e.g. v0.2.0-beta.1)
  --channel <name>      beta or stable (default: beta)
  --dir <path>          Install directory (default: \$HOME/.local/share/llmp)
  --install-dir <path>  Alias for --dir
  --bin-dir <path>      Symlink directory (default: \$HOME/.local/bin)
  --repo <owner/repo>   GitHub repository (default: pmeenan/llmp)
  --skip-checksum       Skip SHA256SUMS.txt verification (not recommended)
  --dry-run             Print resolved platform and URLs without installing
  -h, --help            Show this help
EOF
}

log() {
    printf '%s\n' "$*"
}

err() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

need_cmd() {
    command -v "$1" >/dev/null 2>&1 || err "required command not found: $1"
}

main() {
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --version)
                [ "$#" -ge 2 ] || err "--version requires a value"
                VERSION="$2"
                shift 2
                ;;
            --channel)
                [ "$#" -ge 2 ] || err "--channel requires a value"
                CHANNEL="$2"
                shift 2
                ;;
            --dir|--install-dir)
                [ "$#" -ge 2 ] || err "$1 requires a value"
                INSTALL_DIR="$2"
                shift 2
                ;;
            --bin-dir)
                [ "$#" -ge 2 ] || err "--bin-dir requires a value"
                BIN_DIR="$2"
                shift 2
                ;;
            --repo)
                [ "$#" -ge 2 ] || err "--repo requires a value"
                REPO="$2"
                shift 2
                ;;
            --skip-checksum)
                SKIP_CHECKSUM=1
                shift
                ;;
            --dry-run)
                DRY_RUN=1
                shift
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                err "unknown argument: $1 (use --help)"
                ;;
        esac
    done

    case "$CHANNEL" in
        beta|stable) ;;
        *) err "unsupported --channel '${CHANNEL}' (expected: beta, stable)" ;;
    esac

    DOWNLOADER=""
    if command -v curl >/dev/null 2>&1; then
        DOWNLOADER="curl"
    elif command -v wget >/dev/null 2>&1; then
        DOWNLOADER="wget"
    elif [ "$DRY_RUN" != "1" ]; then
        err "curl or wget is required"
    fi

    if [ "$DRY_RUN" != "1" ]; then
        need_cmd tar
    fi

    fetch_text() {
        url="$1"
        if [ "$DOWNLOADER" = "curl" ]; then
            curl -fsSL "$url"
        else
            wget -qO- "$url"
        fi
    }

    download_file() {
        url="$1"
        dest="$2"
        if [ "$DOWNLOADER" = "curl" ]; then
            curl -fL --retry 3 --retry-delay 2 -o "$dest" "$url"
        else
            wget -q -O "$dest" "$url"
        fi
    }

    resolve_latest_version() {
        chan="$1"
        if [ "$chan" = "stable" ]; then
            latest_url="https://github.com/${REPO}/releases/latest"
            if [ "$DOWNLOADER" = "curl" ]; then
                final_url=$(curl -fsSL -o /dev/null -w '%{url_effective}' "$latest_url" 2>/dev/null || true)
            else
                final_url=$(wget --max-redirect=5 --spider -S "$latest_url" 2>&1 \
                    | awk 'tolower($1) == "location:" {loc=$2} END {print loc}' | tr -d '\r' || true)
            fi
            tag=""
            case "$final_url" in
                */releases/tag/*) tag="${final_url##*/releases/tag/}" ;;
            esac
            if [ -n "$tag" ]; then
                printf '%s' "$tag"
                return
            fi
        else
            api_url="https://api.github.com/repos/${REPO}/releases?per_page=20"
            body=$(fetch_text "$api_url" 2>/dev/null || true)
            # Extract the first non-draft release tag_name from the JSON array.
            tag=$(printf '%s\n' "$body" | awk '
                /"draft"[[:space:]]*:[[:space:]]*true/ { draft = 1 }
                /"draft"[[:space:]]*:[[:space:]]*false/ { draft = 0 }
                /"tag_name"[[:space:]]*:/ && draft == 0 {
                    sub(/.*"tag_name"[[:space:]]*:[[:space:]]*"/, "")
                    sub(/".*/, "")
                    print
                    exit
                }
            ' || true)
            if [ -n "$tag" ]; then
                printf '%s' "$tag"
                return
            fi
        fi
        err "could not determine latest ${chan} release for ${REPO}; pass --version <tag> explicitly"
    }

    detect_os() {
        os_raw=$(uname -s)
        case "$os_raw" in
            Linux) printf 'linux' ;;
            *) err "unsupported OS: ${os_raw} (llmpalooza currently publishes Linux releases only)" ;;
        esac
    }

    detect_arch() {
        arch_raw=$(uname -m)
        case "$arch_raw" in
            x86_64|amd64) printf 'amd64' ;;
            aarch64|arm64) printf 'arm64' ;;
            *) err "unsupported architecture: ${arch_raw} (expected x86_64 or aarch64)" ;;
        esac
    }

    sha256_file() {
        file="$1"
        if command -v sha256sum >/dev/null 2>&1; then
            sha256sum "$file" | awk '{print $1}'
        elif command -v shasum >/dev/null 2>&1; then
            shasum -a 256 "$file" | awk '{print $1}'
        else
            err "sha256sum or shasum is required for checksum verification (or pass --skip-checksum)"
        fi
    }

    verify_checksum() {
        sums_file="$1"
        asset_name="$2"
        asset_path="$3"

        expected=$(awk -v f="$asset_name" '$2 == f || $2 == ("*" f) { print $1; exit }' "$sums_file")
        if [ -z "$expected" ]; then
            err "checksum for ${asset_name} not found in SHA256SUMS.txt"
        fi
        actual=$(sha256_file "$asset_path")
        if [ "$actual" != "$expected" ]; then
            err "checksum mismatch for ${asset_name} (expected ${expected}, got ${actual})"
        fi
    }

    OS=$(detect_os)
    ARCH=$(detect_arch)

    if [ -z "$VERSION" ]; then
        if [ "$DRY_RUN" = "1" ] && [ -z "$DOWNLOADER" ]; then
            VERSION="latest-${CHANNEL}"
        else
            VERSION=$(resolve_latest_version "$CHANNEL")
        fi
    fi

    # Normalize tag vs tarball version (tag v0.2.0-beta.1 -> asset 0.2.0-beta.1).
    case "$VERSION" in
        v*)
            TAG="$VERSION"
            VER="${VERSION#v}"
            ;;
        latest-*)
            TAG="$VERSION"
            VER="$VERSION"
            ;;
        *)
            TAG="v${VERSION}"
            VER="$VERSION"
            ;;
    esac

    ASSET="llmp-${VER}-${OS}-${ARCH}.tar.gz"
    BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
    ASSET_URL="${BASE_URL}/${ASSET}"
    SUMS_URL="${BASE_URL}/SHA256SUMS.txt"

    resolve_abs_path() {
        p="$1"
        while [ "${p%/}" != "$p" ] && [ "$p" != "/" ]; do
            p="${p%/}"
        done
        if [ -z "$p" ]; then
            err "path must not be empty"
        fi
        case "$p" in
            /*) abs="$p" ;;
            *) abs="$(pwd)/$p" ;;
        esac
        if [ -d "$abs" ]; then
            (cd "$abs" && pwd)
        else
            parent="$(dirname "$abs")"
            base="$(basename "$abs")"
            if [ -d "$parent" ]; then
                parent_abs="$(cd "$parent" && pwd)"
                if [ "$parent_abs" = "/" ]; then
                    printf '/%s\n' "$base"
                else
                    printf '%s/%s\n' "$parent_abs" "$base"
                fi
            else
                printf '%s\n' "$abs"
            fi
        fi
    }

    validate_install_dir() {
        dir="$1"
        if [ "$dir" = "/" ]; then
            err "refusing to install into /"
        fi
        if [ -L "$dir" ]; then
            err "refusing to replace symlink '${dir}'; pass a real directory path"
        fi
        if [ -e "$dir" ]; then
            if [ ! -d "$dir" ]; then
                err "refusing to replace non-directory '${dir}'"
            fi
            for storage_sub in models installed spill checkpoints; do
                if [ -e "${dir}/${storage_sub}" ]; then
                    err "refusing to replace '${dir}': contains persistent storage directory '${storage_sub}'"
                fi
            done
            if [ -n "$(ls -A "$dir")" ]; then
                if [ ! -f "${dir}/.llmp-install-marker" ] && [ ! -f "${dir}/bin/llmp" ]; then
                    err "refusing to replace non-empty directory '${dir}': not an existing llmp installation (missing .llmp-install-marker or bin/llmp)"
                fi
            fi
        fi
    }

    INSTALL_DIR=$(resolve_abs_path "$INSTALL_DIR")
    BIN_DIR=$(resolve_abs_path "$BIN_DIR")

    log "Repository:  ${REPO}"
    log "Channel:     ${CHANNEL}"
    log "Release:     ${TAG} (${VER})"
    log "Platform:    ${OS}/${ARCH}"
    log "Archive:     ${ASSET_URL}"
    log "Checksums:   ${SUMS_URL}"
    log "Install dir: ${INSTALL_DIR}"
    log "Bin dir:     ${BIN_DIR}"

    if [ "$DRY_RUN" = "1" ]; then
        log ""
        log "Dry run only; nothing downloaded or modified."
        exit 0
    fi

    validate_install_dir "$INSTALL_DIR"

    TMP_DIR=$(mktemp -d)
    trap 'rm -rf "$TMP_DIR"' EXIT INT TERM

    log "Downloading ${ASSET}..."
    download_file "$ASSET_URL" "${TMP_DIR}/${ASSET}"

    if [ "$SKIP_CHECKSUM" != "1" ]; then
        log "Verifying SHA-256 checksum..."
        download_file "$SUMS_URL" "${TMP_DIR}/SHA256SUMS.txt"
        verify_checksum "${TMP_DIR}/SHA256SUMS.txt" "$ASSET" "${TMP_DIR}/${ASSET}"
    else
        log "WARNING: skipping SHA256SUMS.txt verification (--skip-checksum)"
    fi

    STAGE_DIR="${TMP_DIR}/stage"
    mkdir -p "$STAGE_DIR"
    tar -xzf "${TMP_DIR}/${ASSET}" --strip-components=1 -C "$STAGE_DIR"

    mkdir -p "$(dirname "$INSTALL_DIR")" "$BIN_DIR"
    INSTALL_DIR=$(resolve_abs_path "$INSTALL_DIR")
    BIN_DIR=$(resolve_abs_path "$BIN_DIR")
    validate_install_dir "$INSTALL_DIR"
    printf 'llmpalooza\nversion=%s\nchannel=%s\nrepo=%s\ninstall_dir=%s\n' \
        "$VER" "$CHANNEL" "$REPO" "$INSTALL_DIR" > "${STAGE_DIR}/.llmp-install-marker"

    PREV_DIR=""
    if [ -e "$INSTALL_DIR" ]; then
        PREV_DIR="${INSTALL_DIR}.prev.$$"
        mv "$INSTALL_DIR" "$PREV_DIR"
    fi
    if ! mv "$STAGE_DIR" "$INSTALL_DIR"; then
        if [ -n "$PREV_DIR" ] && [ -e "$PREV_DIR" ]; then
            mv "$PREV_DIR" "$INSTALL_DIR"
        fi
        err "failed to move staged install into ${INSTALL_DIR}"
    fi
    if [ -n "$PREV_DIR" ]; then
        rm -rf "$PREV_DIR"
    fi

    ln -sf "${INSTALL_DIR}/bin/llmp" "${BIN_DIR}/llmp"

    log ""
    log "Installed llmp (${VER}) to ${INSTALL_DIR}"
    log "Symlinked ${BIN_DIR}/llmp -> ${INSTALL_DIR}/bin/llmp"

    case ":${PATH}:" in
        *":${BIN_DIR}:"*) ;;
        *)
            log ""
            log "Add ${BIN_DIR} to your PATH:"
            log "  export PATH=\"${BIN_DIR}:\$PATH\""
            ;;
    esac

    log ""
    log "Next steps:"
    log "  llmp doctor"
    log "  llmp service install --user"
    log "  llmp init"
}

main "$@"
