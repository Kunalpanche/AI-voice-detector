import uvicorn
import os
from dotenv import load_dotenv

load_dotenv()

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", 8000)),
        workers=1,  # Single worker to keep model in memory
        limit_concurrency=100,
        limit_max_requests=10000,  # Restart worker after 10k requests
        timeout_keep_alive=75,
        timeout_graceful_shutdown=10,
        log_level="info",
        access_log=True
    )
