import sqlite3
from datetime import datetime

# Connexion à la base (le fichier parking.db est créé s'il n'existe pas)
connexion = sqlite3.connect("parking.db")
curseur = connexion.cursor()

# 1. Création de la table parking_log (comme dans le schéma)
curseur.execute("""
    CREATE TABLE IF NOT EXISTS parking_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        plate TEXT NOT NULL,
        entry_time TEXT NOT NULL,
        exit_time TEXT,
        duration_minutes REAL
    )
""")

# 2. Création des deux index du schéma (recherche plus rapide)
curseur.execute("""
    CREATE INDEX IF NOT EXISTS idx_plate_active
    ON parking_log (plate, exit_time)
""")
curseur.execute("""
    CREATE INDEX IF NOT EXISTS idx_parking_log_recent
    ON parking_log (id DESC)
""")

# Valider (sauvegarder) les créations
connexion.commit()

# La plaque : plus tard elle viendra de l'OCR, ici on la met à la main
plaque = "123 تونس 4567"

# 3. Vérifier si le véhicule est déjà dans le parking
# (une ligne avec exit_time vide = véhicule encore présent)
curseur.execute(
    "SELECT id FROM parking_log WHERE plate = ? AND exit_time IS NULL",
    (plaque,)
)
deja_present = curseur.fetchone()

if deja_present is not None:
    print("Véhicule déjà présent :", plaque)

else:
    # 4. Enregistrer l'entrée avec la date et l'heure actuelles
    maintenant = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    curseur.execute(
        "INSERT INTO parking_log (plate, entry_time) VALUES (?, ?)",
        (plaque, maintenant)
    )
    connexion.commit()
    print("Entrée enregistrée :", plaque, "à", maintenant)

# 5. Afficher tout le contenu de la table (le plus récent en premier)
print("----- Contenu de parking_log -----")
curseur.execute("SELECT * FROM parking_log ORDER BY id DESC")
for ligne in curseur.fetchall():
    print(ligne)

# Fermer la connexion
connexion.close()
