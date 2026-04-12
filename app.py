"""Root app.py - delegates to server.app for HF Spaces compatibility."""
from server.app import app, demo, main

if __name__ == "__main__":
    main()
