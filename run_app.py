import os
import sys
import subprocess
import time

# Ensure UTF-8 output on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


def main():
    print("=" * 60)
    print("Starting AI Resume & Outreach Web Application")
    print("=" * 60)

    python_executable = sys.executable

    # Start FastAPI backend
    print("Starting FastAPI backend on port 8000...")
    api_process = subprocess.Popen(
        [python_executable, "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"],
    )

    # Allow FastAPI a moment to bind
    time.sleep(2)

    # Start Streamlit frontend
    print("Starting Streamlit frontend on port 8501...")
    streamlit_process = subprocess.Popen(
        [python_executable, "-m", "streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"],
    )

    print("\n" + "=" * 60)
    print("System Ready!")
    print("Frontend (Streamlit): http://localhost:8501")
    print("Backend (FastAPI API Docs): http://localhost:8000/docs")
    print("=" * 60)
    print("Press Ctrl+C to terminate both servers.\n")

    try:
        while True:
            time.sleep(1)
            # Check if either process died unexpectedly
            if api_process.poll() is not None:
                print("FastAPI backend stopped.")
                break
            if streamlit_process.poll() is not None:
                print("Streamlit frontend stopped.")
                break
    except KeyboardInterrupt:
        print("\nShutting down servers...")
    finally:
        api_process.terminate()
        streamlit_process.terminate()
        api_process.wait()
        streamlit_process.wait()
        print("Servers stopped cleanly.")


if __name__ == "__main__":
    main()
