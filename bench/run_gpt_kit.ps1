# Measure a Databricks GPT endpoint on the PUBLIC box benchmark (no company images).
#
# Run from the Visual-Ai folder in PowerShell, with the venv active:
#   $env:DATABRICKS_TOKEN = "<your token>"      # typed in YOUR terminal only, never committed
#   .\bench\run_gpt_kit.ps1 -WorkspaceHost "<workspace-host>" -Model "databricks-gpt-5-2"
#
# It downloads public datasets (~3.5-5.5 GB), builds the test sets, asks the model for
# boxes, and writes small result files to bench_results\<tag>\. Safe to stop and re-run:
# finished images are skipped. Share the results by pushing them (see end of script).

param(
    [Parameter(Mandatory = $true)][string]$WorkspaceHost,
    [string]$Model = "databricks-gpt-5-2",
    [string]$Tag = "gpt52",
    [switch]$SkipPcb
)

$ErrorActionPreference = "Stop"
if (-not $env:DATABRICKS_TOKEN) { throw "Set `$env:DATABRICKS_TOKEN first (in this terminal only)." }
$py = "python"

& $py -m pip install -q requests opencv-python numpy pandas

# 1. public data
New-Item -ItemType Directory -Force bench_data\mvtec2, bench_data\visa, bench_data\mpdd, bench_work, "bench_results\$Tag" | Out-Null
if (-not (Test-Path bench_data\mpdd\MPDD)) {
    Write-Host "Downloading MPDD metal parts (1.8 GB, CC BY-NC-SA 4.0, research use)..."
    curl.exe -L -o bench_data\mpdd\MPDD.zip https://huggingface.co/datasets/meksamiao/mpdd/resolve/main/MPDD.zip
    tar -xf bench_data\mpdd\MPDD.zip -C bench_data\mpdd
    Remove-Item bench_data\mpdd\MPDD.zip
}
if (-not (Test-Path bench_data\mvtec2\sheet_metal)) {
    Write-Host "Downloading MVTec AD 2 sheet_metal (1.6 GB, CC BY-NC-SA 4.0, research use)..."
    curl.exe -L -o bench_data\mvtec2\sheet_metal.tar.gz https://mvtec-datasets.com/datasets/mvtec_ad2/sheet_metal.tar.gz
    tar -xzf bench_data\mvtec2\sheet_metal.tar.gz -C bench_data\mvtec2
    Remove-Item bench_data\mvtec2\sheet_metal.tar.gz
}
if (-not $SkipPcb -and -not (Test-Path bench_data\visa\split_csv)) {
    Write-Host "Downloading VisA (1.9 GB, CC BY 4.0)..."
    curl.exe -L -o bench_data\visa\VisA.tar https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar
    tar -xf bench_data\visa\VisA.tar -C bench_data\visa
    Remove-Item bench_data\visa\VisA.tar
}

# 2. test sets (same images and ids as the cloud runs)
& $py bench\make_manifest.py --dataset mvtec2 --root bench_data\mvtec2 --categories sheet_metal --out bench_work\sheet_metal.jsonl
& $py bench\make_subsets.py --sm bench_work\sheet_metal.jsonl --out bench_work
& $py bench\make_manifest.py --dataset mpdd --root bench_data\mpdd\MPDD --out bench_work\mpdd.jsonl
& $py bench\make_subsets.py --mpdd bench_work\mpdd.jsonl --out bench_work
if (-not $SkipPcb) {
    & $py bench\make_manifest.py --dataset visa --root bench_data\visa --categories pcb1 pcb2 pcb3 pcb4 --max-per-class 50 --out bench_work\visa_pcb.jsonl
    & $py bench\make_subsets.py --pcb bench_work\visa_pcb.jsonl --out bench_work
}

# 3. model runs, most important first
$env:VLM_BASE_URL = "https://$WorkspaceHost/serving-endpoints"
$env:VLM_API_KEY = $env:DATABRICKS_TOKEN
$env:VLM_MODEL = $Model
# metal parts first: zero-shot (no reference photo, the usual case) and few-shot
& $py bench\run_vlm.py --manifest bench_work\mpdd60.jsonl --variant noref --out "bench_results\$Tag\mpdd60_noref.jsonl"
& $py bench\run_vlm.py --manifest bench_work\mpdd60.jsonl --variant app   --out "bench_results\$Tag\mpdd60_app.jsonl"
$sets = @("sm90")
if (-not $SkipPcb) { $sets += "pcb60" }
foreach ($s in $sets) {
    $cand = "bench\candidates\$($s)_cand5.jsonl"
    & $py bench\run_vlm.py --manifest "bench_work\$s.jsonl" --variant app    --out "bench_results\$Tag\$($s)_app.jsonl"
    & $py bench\run_vlm.py --manifest "bench_work\$s.jsonl" --variant select --candidates $cand --out "bench_results\$Tag\$($s)_select.jsonl"
    & $py bench\run_vlm.py --manifest "bench_work\$s.jsonl" --variant noref  --out "bench_results\$Tag\$($s)_noref.jsonl"
}

Write-Host ""
Write-Host "Done. Results are in bench_results\$Tag (box coordinates on public images only)."
Write-Host "To share them:"
Write-Host "  git checkout -b results-$Tag"
Write-Host "  git add -f bench_results\$Tag"
Write-Host "  git commit -m `"Benchmark results: $Tag`""
Write-Host "  git push -u origin results-$Tag"
