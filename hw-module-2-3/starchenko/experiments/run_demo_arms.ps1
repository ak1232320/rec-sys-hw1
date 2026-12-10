# Scores the HW2 teaching sample (100 users, 2021-06-01) through the unchanged course starter
# (hw-module-2-3/course/far-trans, 86df0e8) with the unchanged Session 2 plugin.
# Usage: run_demo_arms.ps1 <data dir> <plugin inputs dir> <output dir>
# ASCII only: Windows PowerShell 5.1 reads BOM-less scripts as ANSI.
$data, $inputs, $out = $args[0], $args[1], $args[2]
$s3 = Split-Path -Parent $PSScriptRoot
$starter = Join-Path (Split-Path -Parent $s3) "course\far-trans\starter.py"
$plugin = Join-Path (Split-Path -Parent (Split-Path -Parent $s3)) "hw-module-2-2\starchenko\experiments\prefix_plugin.py"
$timing = [ordered]@{}
$runs = @(@("baseline_default50", "", ""), @("recency", "isin", "recency"), @("lr", "isin", "lr"),
          @("list_isin", "isin", "input_order"), @("llm_isin", "isin", "llm"),
          @("llm_perm1", "perm1", "llm"), @("llm_perm2", "perm2", "llm"), @("llm_perm3", "perm3", "llm"))
foreach ($r in $runs) {
    $name, $listing, $arm = $r[0], $r[1], $r[2]
    if ($listing -ne "" -and -not (Test-Path (Join-Path $inputs "$listing\raw_outputs.jsonl"))) { continue }
    $dst = Join-Path $out $name
    New-Item -ItemType Directory -Force $dst | Out-Null
    $t = Measure-Command {
        if ($name -eq "baseline_default50") {
            python $starter run --data-dir $data --output-dir $dst | Out-File -Encoding utf8 (Join-Path $dst "console.txt")
        } else {
            $env:PREFIX_ARM = $arm
            $env:PREFIX_DIR = Join-Path $inputs $listing
            python $starter run --data-dir $data --output-dir $dst --plugin $plugin --candidate-count 767 |
                Out-File -Encoding utf8 (Join-Path $dst "console.txt")
        }
    }
    $timing[$name] = [math]::Round($t.TotalSeconds, 1)
}
$timing | ConvertTo-Json | Out-File -Encoding utf8 (Join-Path $out "starter_wallclock_seconds.json")
$timing
