param(
    [Parameter(Mandatory = $true)]
    [string]$PythonPath,
    [Parameter(Mandatory = $true)]
    [string]$WheelPath
)

$ErrorActionPreference = "Stop"

New-Item -ItemType Directory -Path (Split-Path -Parent $WheelPath) -Force | Out-Null
& curl.exe --fail --location --continue-at - --output $WheelPath `
    "https://download.pytorch.org/whl/cu128/torch-2.11.0%2Bcu128-cp313-cp313-win_amd64.whl"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $PythonPath -m pip install --no-cache-dir $WheelPath torchvision `
    --index-url https://download.pytorch.org/whl/cu128
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $PythonPath -m pip install --no-cache-dir numpy tifffile matplotlib
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $PythonPath -c "import sys, torch; print('torch=', torch.__version__); print('cuda_available=', torch.cuda.is_available()); print('gpu=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); sys.exit(0 if torch.cuda.is_available() else 1)"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $PythonPath agents-devesh/ml/unet.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $PythonPath agents-devesh/ml/download_dataset.py --download --max-per-split 2
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $PythonPath agents-devesh/ml/explore_dataset.py --max-chips 6 --visualize 6
exit $LASTEXITCODE
