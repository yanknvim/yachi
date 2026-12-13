{
  description = "Yachi-12B: Gemma 4 12B + Qwen3-TTS Full-Duplex development environment (ROCm / uv)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfree = true;
      };

      runtimeLibs = with pkgs; [
        stdenv.cc.cc.lib
        zlib
        zstd
        bzip2
        xz
        ncurses
        libxml2
        libdrm
        numactl
        elfutils
        libffi
        openssl
        # Audio I/O & DSP libraries
        libsndfile
        sox
        portaudio
        ffmpeg.lib
        alsa-lib
      ];
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        name = "yachi-12b-rocm";

        packages = with pkgs; [
          python312
          uv
          ruff
          git
          pkg-config
          # Audio CLI tools (required by librosa / soundfile / qwen-tts)
          ffmpeg
          sox
          # AMD ROCm diagnostics (lightweight; PyTorch wheel ships its own ROCm 7.2 runtime)
          rocmPackages.rocminfo
          rocmPackages.rocm-smi
        ];

        env = {
          UV_PYTHON = "${pkgs.python312}/bin/python3";
          UV_PYTHON_DOWNLOADS = "never";
          # Isolate discrete AMD Radeon RX 9070 XT (gfx1201, device 0) from Ryzen iGPU (gfx1036, device 1)
          HIP_VISIBLE_DEVICES = "0";
          # Avoid multi-threaded shard loading spikes during 4-bit quantization on 16GB VRAM
          HF_DEACTIVATE_ASYNC_LOAD = "1";
          # Keep ROCm allocator compact on 16GB VRAM (RX 9070 XT)
          PYTORCH_HIP_ALLOC_CONF = "garbage_collection_threshold:0.5,max_split_size_mb:64";
          # Enable ROCm Flash/Memory-Efficient SDPA on RDNA 4 (gfx1201)
          TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL = "1";
        };

        shellHook = ''
          export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath runtimeLibs}:/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          if [ -d .venv/bin ]; then
            export PATH="$PWD/.venv/bin:$PATH"
          fi
          echo "[yachi] Nix devShell ready (Python $(python3 --version | cut -d' ' -f2), uv $(uv --version | cut -d' ' -f2))"
          echo "[yachi] Run 'uv sync --all-extras' to install/update dependencies, then 'uv run python scripts/check_env.py'"
        '';
      };
    };
}
