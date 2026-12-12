# Neuro Scan Frontend

Next.js frontend for the Neuro Scan FastAPI inference API.

## Local development

```powershell
cd frontend
npm install
Copy-Item .env.example .env.local
```

Set `NEXT_PUBLIC_API_URL` in `.env.local` to your running FastAPI API URL, then:

```powershell
npm run dev
```

Open http://localhost:3000.

## Vercel

Import the `LaKsHyA-17/NEURO-SCAN` repository and set **Root Directory** to `frontend`. Add the environment variable `NEXT_PUBLIC_API_URL` with the public Render backend URL, then deploy.
