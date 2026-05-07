import subprocess
import time
import sys
import os

def run_experiment():
    print("Running experiment: main_fedprox_noniid")
    print("Strategy: fedprox, IID: False, Quantization: True, Pruning: True")
    
    os.chdir(os.path.dirname(os.path.dirname(__file__)))
    
    # Lancer le serveur
    server = subprocess.Popen([sys.executable, "server/server.py"])
    time.sleep(5)
    
    # Lancer les clients
    clients = []
    for i in range(6):
        clients.append(subprocess.Popen([sys.executable, "client/client.py", str(i)]))
    
    # Attendre
    print("Training in progress... (60 seconds)")
    time.sleep(60)
    
    # Afficher les résultats
    if os.path.exists("logs/metrics.csv"):
        print("\n" + "="*50)
        print("RESULTS")
        print("="*50)
        os.system("tail -20 logs/metrics.csv")
    else:
        print("No metrics file found")
    
    # Arrêter
    server.terminate()
    for c in clients:
        c.terminate()

if __name__ == "__main__":
    run_experiment()