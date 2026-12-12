# Neuro Scan deployment

This repository keeps the research project and both deployment components together.

- **Vercel frontend:** `frontend/` (Next.js)
- **Render backend:** repository root (FastAPI `app.py` and `models/resnet18_clean.pth`)

## Render backend

Create a Web Service from this repository and use the repository root as the Root Directory. Use the settings in `render.yaml`, or enter:

- Build: install CPU PyTorch and then `render-requirements.txt`
- Start: `uvicorn app:app --host 0.0.0.0 --port $PORT`
- Health check: `/health`

After deployment, open the service URL. It should return a JSON status message.

Set the Render environment variable `FRONTEND_ORIGIN` to the exact Vercel origin, for example `https://your-project.vercel.app` (no trailing slash).

## Vercel frontend

Import this same GitHub repository in Vercel and set **Root Directory** to `frontend`. Add:

`NEXT_PUBLIC_API_URL=https://YOUR-RENDER-SERVICE.onrender.com`

Deploy, then update Render's `FRONTEND_ORIGIN` with the actual Vercel domain.

## Local run

Backend (from repository root):

```powershell
python -m pip install torch==2.5.1+cpu torchvision==0.20.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r render-requirements.txt
uvicorn app:app --reload
```

Frontend (in a second terminal):

```powershell
cd frontend
npm install
Copy-Item .env.example .env.local
# Set NEXT_PUBLIC_API_URL=http://127.0.0.1:8000 in frontend/.env.local
npm run dev
```

## Important

The Render free instance has tight memory and CPU limits. Loading the 44.8 MB ResNet18 checkpoint and importing PyTorch may exceed the available memory. If the service fails during startup or inference, inspect Render logs before changing the model. Do not delete the research dataset, notebooks, model checkpoints, or Streamlit app as part of this deployment.
 
Neuro Scan is an educational research demonstration, not a clinically validated diagnostic system.
