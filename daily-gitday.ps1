gitday today

$todayFile = "gitday-" + (Get-Date -Format 'yyyy-MM-dd') + ".txt"

if (Test-Path "prompt.txt") {
    Move-Item -Force "prompt.txt" $todayFile
    Write-Host "Saved daily git summary to $todayFile"
} else {
    Write-Host "prompt.txt was not created. gitday may have failed."
}