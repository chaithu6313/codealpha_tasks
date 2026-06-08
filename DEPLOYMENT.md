# 🚀 Deployment Instructions — AutoPrice AI

## Local Development

```bash
# 1. Clone repository
git clone https://github.com/YOUR_USERNAME/Car-Price-Prediction.git
cd Car-Price-Prediction

# 2. Set up virtual environment
python -m venv venv
source venv/bin/activate      # Linux/macOS
venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train all models (generates models/ and reports/)
python src/train.py

# 5. Launch Streamlit app
streamlit run app/app.py

# App opens at: http://localhost:8501
```

---

## Streamlit Community Cloud (Free Hosting)

1. Push your project to **GitHub** (models/ folder must be committed)
2. Visit [share.streamlit.io](https://share.streamlit.io)
3. Click **"New app"**
4. Configure:
   - **Repository:** `YOUR_USERNAME/Car-Price-Prediction`
   - **Branch:** `main`
   - **Main file path:** `app/app.py`
5. Click **Deploy** — Live in ~2 minutes

---

## Hugging Face Spaces

```bash
# Create a new Space at huggingface.co/new-space
# SDK: Streamlit | Hardware: CPU Basic (Free)

# Upload files via Git:
git clone https://huggingface.co/spaces/YOUR_USERNAME/car-price-ai
cp -r Car-Price-Prediction/* huggingface-space/
cd huggingface-space
git add . && git commit -m "Deploy AutoPrice AI"
git push
```

---

## Docker (Optional)

```dockerfile
# Dockerfile (add to project root)
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

```bash
docker build -t autoprice-ai .
docker run -p 8501:8501 autoprice-ai
```

---

## Startup Tips to Look Like a Real Product

1. **Custom domain**: Connect your Streamlit Cloud app to a custom domain via Cloudflare
2. **Demo video**: Record a Loom walkthrough for your portfolio
3. **GitHub badges**: Add CI/CD badges and code coverage to README
4. **GitHub Actions**: Add a workflow that retrains the model weekly
5. **Model versioning**: Use MLflow or DVC to track model versions
