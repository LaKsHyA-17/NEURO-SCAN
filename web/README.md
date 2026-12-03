# Neuro Scan — Vercel frontend

This Next.js frontend is intended to be deployed as a separate Vercel project from the existing Streamlit app.

## Local development

```bash
cd web
npm install
cp .env.example .env.local
npm run dev
```

Set `NEXT_PUBLIC_API_URL` to the base URL of a separately hosted Python inference API.

## API contract

The frontend sends `POST {NEXT_PUBLIC_API_URL}/predict` as `multipart/form-data` with a file field named `file`. The API should return JSON with:

```json
{
  "class_name": "glioma",
  "confidence": 0.91,
  "probabilities": {
    "glioma": 0.91,
    "meningioma": 0.03,
    "notumor": 0.02,
    "pituitary": 0.04
  },
  "gradcam_url": "https://..."
}
```

`probabilities` and `gradcam_url` are optional. The backend must enable CORS for the deployed Vercel domain. This frontend does not simulate results; predictions require a real backend.

## Deploy

Import this repository in Vercel and set **Root Directory** to `web`. Add `NEXT_PUBLIC_API_URL` in Vercel project environment variables, then deploy. Keep model weights and private data out of the frontend bundle.

## Safety

Educational research only. Not clinically validated; not for diagnosis or medical decisions. Avoid uploading identifiable patient data.
