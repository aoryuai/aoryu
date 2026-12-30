$ErrorActionPreference='SilentlyContinue'
while($true){
  $h = try { Invoke-RestMethod http://127.0.0.1:9000/health -TimeoutSec 2 } catch { $null }
  $p = Get-Process aoryu-engine-rs -ErrorAction SilentlyContinue | Select-Object -First 1
  $gpu = (nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu --format=csv,noheader 2>$null)
  $cpu = if($p){[math]::Round($p.CPU,1)}else{'-'}
  $ws = if($p){[math]::Round($p.WorkingSet64/1MB,0)}else{0}
  $model = if($h){$h.model}else{'-'}
  $loaded = if($h){$h.loaded}else{'-'}
  Write-Host ("{0} | model={1} loaded={2} | cpu={3}s ws={4}MB | gpu={5}" -f (Get-Date -Format HH:mm:ss), $model, $loaded, $cpu, $ws, ($gpu.Trim()))
  Start-Sleep 2
}
