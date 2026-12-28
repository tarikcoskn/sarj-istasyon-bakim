import sys, os, socket, threading, webbrowser, time, urllib.request
from pathlib import Path
import streamlit, pandas, numpy, plotly.express, plotly.graph_objects, sklearn.ensemble, sklearn.metrics, joblib
from streamlit.web import cli

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    root = Path(sys.executable if getattr(sys,'frozen',False) else __file__).resolve().parent
    os.chdir(root)
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        port = s.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    print("Sarj istasyonu paneli | Kapatmak icin bu pencereyi kapatin.",url,flush=True)
    def show():
        for i in range(120):
            try:
                with urllib.request.urlopen(url+'/_stcore/health',timeout=1) as r:
                    if r.status==200:
                        if '--test' not in sys.argv and not os.environ.get('PANEL_TEST'):
                            webbrowser.open(url)
                        return
            except OSError:
                time.sleep(.5)
    threading.Thread(target=show,daemon=True).start()
    sys.argv=['streamlit','run',str(root/'app/dashboard.py'),'--server.address=127.0.0.1',f'--server.port={port}','--server.headless=true','--server.fileWatcherType=none','--browser.gatherUsageStats=false','--global.developmentMode=false']
    cli.main()
