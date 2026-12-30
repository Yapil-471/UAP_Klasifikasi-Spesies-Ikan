import threading
import webbrowser

from app.app import app

URL = "http://127.0.0.1:5000"

# tunggu 2 detik sampai server siap, lalu buka browser
threading.Timer(2, webbrowser.open, [URL]).start()
app.run(port=5000)