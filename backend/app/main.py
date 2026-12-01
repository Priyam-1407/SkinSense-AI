from fastapi import FastAPI

from app.routes.upload import router as upload_router

app = FastAPI(
    title="SkinSense AI",
    description="AI-powered skincare ingredient analysis",
    version="1.0.0",
)

app.include_router(upload_router)


@app.get("/")
def home():
    return {
        "message": "Welcome to SkinSense AI",
        "status": "Application is running",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
    }
