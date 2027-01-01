@echo off
rem Double-click to watch Mr. 147 play live in your browser. Close this window to stop.
cd /d "%~dp0"
uv run --frozen --extra train --with "mujoco>=3.3" python -m mr147.pool.play --live --camera models\pool.pt --reader models\pool-reader.pt %*
pause
