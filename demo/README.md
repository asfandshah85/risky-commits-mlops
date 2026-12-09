# Demo requests (used in the video)

Start the API (`uvicorn serve.app:app --port 8000`, or `docker compose up` and use port 8080), then:

PowerShell:
```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType "application/json" -InFile demo/small_commit.json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType "application/json" -InFile demo/risky_commit.json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType "application/json" -InFile demo/invalid_commit.json
```
bash / Git Bash:
```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d @demo/risky_commit.json
```
Or open http://localhost:8000/docs and use "Try it out".
