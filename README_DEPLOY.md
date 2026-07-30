# 100% Free Deployment Guide (`oplftsf` React TS Frontend)

This guide provides step-by-step instructions to deploy the interactive React + TypeScript web application for **100% FREE** on either **Hugging Face Static Spaces** or **Cloudflare Pages**.

---

## Option 1: Hugging Face Static Space (100% Free)

Hugging Face allows hosting static React/Vite web applications completely free of charge with zero credit card required.

### Steps to Deploy on HF Static Spaces:

1. Log into your [Hugging Face Account](https://huggingface.co/) and click **New Space**.
2. Set Space Name: `oplftsf-demo`
3. Select License: `MIT`
4. Select Space SDK: **Static** (`sdk: static`)
5. Click **Create Space**.
6. Clone your newly created Space repository:
   ```bash
   git clone https://huggingface.co/spaces/YOUR_USERNAME/oplftsf-demo
   ```
7. Build the production React bundle in this repository:
   ```bash
   cd frontend
   npm install
   npm run build
   ```
8. Copy the contents of `frontend/dist/` into your cloned HF Space directory:
   ```bash
   cp -r dist/* ../oplftsf-demo/
   ```
9. Commit and push to Hugging Face:
   ```bash
   cd ../oplftsf-demo
   git add .
   git commit -m "Deploy React TS frontend for oplftsf"
   git push
   ```
10. Your interactive web demo will be live immediately at `https://huggingface.co/spaces/YOUR_USERNAME/oplftsf-demo`!

---

## Option 2: Cloudflare Pages (100% Free & Global CDN)

Cloudflare Pages provides free high-speed static hosting with unlimited bandwidth.

### Steps to Deploy on Cloudflare Pages:

1. Log into [Cloudflare Dashboard](https://dash.cloudflare.com/) and navigate to **Workers & Pages** -> **Create Application** -> **Pages**.
2. Connect your GitHub repository (`DivineDemon/oplftsf`).
3. Set the build configuration:
   - **Framework Preset**: `Vite`
   - **Build Command**: `npm run build`
   - **Build Output Directory**: `dist`
   - **Root Directory**: `frontend`
4. Click **Save and Deploy**.
5. Cloudflare will automatically build and deploy your app for free to `https://oplftsf.pages.dev`!

---

## What the Free Interactive Demo Features

- **Live Chat Playground**: Interactive prompt execution simulating domain-specific LLaMA-3 QLoRA extraction accuracy (96.5% F1) vs base model.
- **QLoRA Hyperparameter Studio**: Interactive controls for LoRA rank (`r=16`), alpha (`32`), and 4-bit NF4 double quantization with training loss convergence visualization.
- **Dynamic VRAM Footprint Calculator**: Interactive slider proving **45% GPU memory reduction** via shared base model + dynamic adapter swapper.
- **Request Queue Scheduler**: Interactive scheduler visualization demonstrating **35% GPU idle time reduction**.
