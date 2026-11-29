import re
import sqlite3
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from datetime import datetime

import cv2
import numpy as np
from PIL import Image, ImageTk

FORMAT_DATE = "%Y-%m-%d %H:%M:%S"

# Lecteur OCR : il est lent à charger, donc on ne le charge qu'au premier usage
lecteur = None

# Dernière image chargée (pour pouvoir marquer la plaque à la main)
image_courante = None


# =====================================================================
# PARTIE 1 : BASE DE DONNEES (comme le schéma parking_log)
# =====================================================================

def creer_table():
    connexion = sqlite3.connect("parking.db")
    curseur = connexion.cursor()
    curseur.execute("""
        CREATE TABLE IF NOT EXISTS parking_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            plate TEXT NOT NULL,
            entry_time TEXT NOT NULL,
            exit_time TEXT,
            duration_minutes REAL
        )
    """)
    curseur.execute("""
        CREATE INDEX IF NOT EXISTS idx_plate_active
        ON parking_log (plate, exit_time)
    """)
    curseur.execute("""
        CREATE INDEX IF NOT EXISTS idx_parking_log_recent
        ON parking_log (id DESC)
    """)
    connexion.commit()
    connexion.close()


def enregistrer_entree(plaque):
    # Retourne "ok" ou "deja_present"
    connexion = sqlite3.connect("parking.db")
    curseur = connexion.cursor()

    curseur.execute(
        "SELECT id FROM parking_log WHERE plate = ? AND exit_time IS NULL",
        (plaque,)
    )
    if curseur.fetchone() is not None:
        statut = "deja_present"
    else:
        maintenant = datetime.now().strftime(FORMAT_DATE)
        curseur.execute(
            "INSERT INTO parking_log (plate, entry_time) VALUES (?, ?)",
            (plaque, maintenant)
        )
        connexion.commit()
        statut = "ok"

    connexion.close()
    return statut


def enregistrer_sortie(plaque):
    # Retourne ("ok", durée en minutes) ou ("aucune_entree", None)
    connexion = sqlite3.connect("parking.db")
    curseur = connexion.cursor()

    # Dernière entrée de cette plaque qui n'a pas encore de sortie
    curseur.execute(
        """SELECT id, entry_time FROM parking_log
           WHERE plate = ? AND exit_time IS NULL
           ORDER BY id DESC LIMIT 1""",
        (plaque,)
    )
    ligne = curseur.fetchone()

    if ligne is None:
        statut = "aucune_entree"
        duree = None
    else:
        id_ligne, heure_entree = ligne
        maintenant = datetime.now()
        entree = datetime.strptime(heure_entree, FORMAT_DATE)

        # Durée = sortie - entrée, convertie en minutes
        duree = round((maintenant - entree).total_seconds() / 60, 1)

        curseur.execute(
            "UPDATE parking_log SET exit_time = ?, duration_minutes = ? WHERE id = ?",
            (maintenant.strftime(FORMAT_DATE), duree, id_ligne)
        )
        connexion.commit()
        statut = "ok"

    connexion.close()
    return statut, duree


def lire_historique():
    connexion = sqlite3.connect("parking.db")
    curseur = connexion.cursor()
    curseur.execute(
        """SELECT plate, entry_time, exit_time, duration_minutes
           FROM parking_log ORDER BY id DESC LIMIT 100"""
    )
    lignes = curseur.fetchall()
    connexion.close()
    return lignes


def compter_presents():
    connexion = sqlite3.connect("parking.db")
    curseur = connexion.cursor()
    curseur.execute("SELECT COUNT(*) FROM parking_log WHERE exit_time IS NULL")
    nombre = curseur.fetchone()[0]
    connexion.close()
    return nombre


# =====================================================================
# PARTIE 2 : TRAITEMENT DE L'IMAGE (plaque, amélioration, OCR)
# =====================================================================

def chercher_par_caracteres(image):
    # Méthode 1 : chercher une ligne de caractères (chiffres) alignés.
    # Marche même quand le contour de la plaque est invisible (plaque noire sur voiture noire).
    # Retourne (x, y, largeur, hauteur) ou None

    # Ramener l'image à 800 pixels de large
    echelle = 800 / image.shape[1]
    petite = cv2.resize(image, None, fx=echelle, fy=echelle)
    hauteur_image, largeur_image = petite.shape[:2]

    gris = cv2.cvtColor(petite, cv2.COLOR_BGR2GRAY)
    gris = cv2.GaussianBlur(gris, (3, 3), 0)
    saturation = cv2.cvtColor(petite, cv2.COLOR_BGR2HSV)[:, :, 1]   # intensité des couleurs

    meilleur_score = 0
    meilleur_rectangle = None

    # Deux essais : caractères clairs sur fond sombre (plaque noire),
    # puis caractères sombres sur fond clair (plaque blanche)
    for operation in [cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT]:
        noyau = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        contraste = cv2.morphologyEx(gris, operation, noyau)
        _, binaire = cv2.threshold(contraste, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Séparer l'image en petites taches (une tache = un caractère possible)
        nombre, _, stats, _ = cv2.connectedComponentsWithStats(binaire)

        # Garder les taches qui ont la forme d'un caractère
        caracteres = []
        for k in range(1, nombre):
            x, y, larg, haut, aire = stats[k]
            hauteur_ok = 0.025 * hauteur_image < haut < 0.12 * hauteur_image
            largeur_ok = 0.1 * haut < larg < 1.15 * haut
            if hauteur_ok and largeur_ok and aire > 0.25 * larg * haut:
                caracteres.append((int(x), int(y), int(larg), int(haut)))

        # Garder les 400 plus grandes (pour rester rapide)
        caracteres = sorted(caracteres, key=lambda c: c[2] * c[3], reverse=True)[:400]

        # Pour chaque caractère, chercher ses voisins : même hauteur, même ligne
        for (x, y, larg, haut) in caracteres:
            centre_x = x + larg / 2
            centre_y = y + haut / 2

            ligne = []
            for (x2, y2, larg2, haut2) in caracteres:
                meme_hauteur = abs(haut2 - haut) < 0.35 * haut
                meme_ligne = abs(y2 + haut2 / 2 - centre_y) < 0.7 * haut
                proche = abs(x2 + larg2 / 2 - centre_x) < 6 * haut
                if meme_hauteur and meme_ligne and proche:
                    ligne.append((x2, y2, larg2, haut2))

            # Une plaque contient au moins 4 caractères alignés
            if len(ligne) >= 4:
                # Retirer les intrus : tout objet trop loin de la droite formée par les autres
                # (cv2.fitLine trouve la droite qui passe au mieux par les centres)
                centres = np.array([[c[0] + c[2] / 2, c[1] + c[3] / 2] for c in ligne], np.float32)
                vx, vy, x0, y0 = cv2.fitLine(centres, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
                ligne = [c for c in ligne
                         if abs((c[0] + c[2] / 2 - x0) * vy - (c[1] + c[3] / 2 - y0) * vx) < 0.3 * haut]

            # Il doit rester au moins 4 caractères après le nettoyage
            if len(ligne) >= 4:
                x_min = min(c[0] for c in ligne)
                x_max = max(c[0] + c[2] for c in ligne)
                y_min = min(c[1] for c in ligne)
                y_max = max(c[1] + c[3] for c in ligne)

                # Agrandir un peu le rectangle autour des caractères
                marge_x = int(0.8 * (y_max - y_min))
                marge_y = int(0.35 * (y_max - y_min))
                x_min = max(0, x_min - marge_x)
                x_max = min(largeur_image, x_max + marge_x)
                y_min = max(0, y_min - marge_y)
                y_max = min(hauteur_image, y_max + marge_y)

                # Le rectangle doit être large comme une plaque
                rapport = (x_max - x_min) / (y_max - y_min)
                if 2 < rapport < 6.5:
                    # Plus il y a de caractères (et plus ils sont grands), meilleur est le score
                    score = len(ligne) ** 2 * haut

                    # Les dates incrustées par l'appareil photo sont souvent jaunes ou orange,
                    # alors qu'une plaque tunisienne est noire et blanche (peu de couleur)
                    pixels_clairs = binaire[y_min:y_max, x_min:x_max] > 0
                    if pixels_clairs.any():
                        couleur = saturation[y_min:y_max, x_min:x_max][pixels_clairs].mean()
                        if couleur > 100:
                            score = score * 0.2
                    if score > meilleur_score:
                        meilleur_score = score
                        meilleur_rectangle = (x_min, y_min, x_max - x_min, y_max - y_min)

    if meilleur_rectangle is None:
        return None

    # Revenir aux coordonnées de la photo d'origine
    return tuple(int(valeur / echelle) for valeur in meilleur_rectangle)


def chercher_par_formes(image):
    # Méthode 2 : chercher une forme de plaque (rectangle large avec beaucoup de bords).
    # Retourne (x, y, largeur, hauteur) ou None

    # 1. Ramener l'image à 800 pixels de large : les photos de téléphone sont
    #    énormes et faussaient les tests de taille
    largeur_originale = image.shape[1]
    echelle = 800 / largeur_originale
    petite = cv2.resize(image, None, fx=echelle, fy=echelle)
    hauteur_image, largeur_image = petite.shape[:2]
    aire_image = hauteur_image * largeur_image

    gris = cv2.cvtColor(petite, cv2.COLOR_BGR2GRAY)
    gris = cv2.bilateralFilter(gris, 11, 17, 17)

    # 2. Deux réglages de Canny : un fixe et un adapté à la luminosité de la photo
    mediane = np.median(gris)
    reglages = [(30, 200), (int(0.66 * mediane), int(1.33 * mediane) + 30)]

    meilleur_score = 0
    meilleur_rectangle = None

    for bas, haut in reglages:
        bords = cv2.Canny(gris, bas, haut)
        bords = cv2.dilate(bords, np.ones((3, 3), np.uint8))   # boucher les petits trous

        contours, _ = cv2.findContours(bords, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            # Rectangle (même incliné) qui entoure la forme
            (centre_x, centre_y), (dim1, dim2), angle = cv2.minAreaRect(contour)
            if dim1 < 1 or dim2 < 1:
                continue
            largeur = max(dim1, dim2)
            hauteur = min(dim1, dim2)
            rapport = largeur / hauteur
            aire = largeur * hauteur

            # Test 1 : forme large (largeur = 2 à 6,5 fois la hauteur)
            # Test 2 : taille raisonnable par rapport à l'image
            if 2 < rapport < 6.5 and 0.003 * aire_image < aire < 0.25 * aire_image:

                # Test 3 : la forme remplit bien son rectangle (c'est un vrai rectangle)
                # Pas de test de luminosité : une plaque noire est sombre,
                # surtout sur une photo sombre
                remplissage = cv2.contourArea(contour) / aire
                x, y, larg_rect, haut_rect = cv2.boundingRect(contour)

                if remplissage > 0.6:
                    # Score : une plaque contient beaucoup de bords (les caractères)
                    # et on préfère la plaque entière à un simple groupe de chiffres
                    zone = gris[y:y + haut_rect, x:x + larg_rect]
                    densite = np.mean(cv2.Canny(zone, 50, 150) > 0)
                    score = densite * remplissage * np.sqrt(aire)

                    if score > meilleur_score:
                        meilleur_score = score
                        meilleur_rectangle = (x, y, larg_rect, haut_rect)

    if meilleur_rectangle is None:
        return None

    # 3. Revenir aux coordonnées de la photo d'origine
    return tuple(int(valeur / echelle) for valeur in meilleur_rectangle)


def trouver_plaque(image):
    # Retourne la plaque découpée et son rectangle (x, y, largeur, hauteur)

    # Méthode 1 : les caractères alignés (marche sur les plaques sombres)
    rectangle = chercher_par_caracteres(image)

    # Méthode 2 si la première ne trouve rien : la forme de la plaque
    if rectangle is None:
        rectangle = chercher_par_formes(image)

    if rectangle is None:
        return None, None

    x, y, largeur, hauteur = rectangle
    x = max(0, x)
    y = max(0, y)
    plaque = image[y:y + hauteur, x:x + largeur]
    if plaque.size == 0:
        return None, None

    return plaque, (x, y, largeur, hauteur)


def ameliorer_plaque(plaque):
    gris = cv2.cvtColor(plaque, cv2.COLOR_BGR2GRAY)
    gris = cv2.resize(gris, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gris = clahe.apply(gris)
    gris = cv2.bilateralFilter(gris, 9, 75, 75)
    _, binaire = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Les plaques tunisiennes sont noires avec des caractères blancs.
    # L'OCR lit mieux du texte noir sur fond blanc : on inverse si l'image est surtout noire
    pourcentage_blanc = cv2.countNonZero(binaire) / binaire.size
    if pourcentage_blanc < 0.5:
        binaire = cv2.bitwise_not(binaire)

    return binaire


def lire_plaque(image):
    global lecteur
    if lecteur is None:
        import easyocr
        lecteur = easyocr.Reader(["ar", "en"])

    resultats = lecteur.readtext(image)
    morceaux = []
    for cadre, texte, confiance in resultats:
        morceaux.append(texte)
    return " ".join(morceaux)


def nettoyer_plaque(texte_brut):
    # Garde les chiffres de chaque côté et reconstruit "123 تونس 4567"
    # Convertir les chiffres arabes en chiffres normaux
    texte = texte_brut.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))

    groupes = re.findall(r"\d+", texte)
    if len(groupes) < 2:
        return None

    gauche = groupes[0]
    droite = groupes[-1]

    if 1 <= len(gauche) <= 3 and 1 <= len(droite) <= 4:
        return gauche + " تونس " + droite
    return None


# =====================================================================
# PARTIE 3 : INTERFACE TKINTER
# =====================================================================

def afficher(image, etiquette, largeur_max, hauteur_max):
    # Affiche une image OpenCV dans une étiquette Tkinter
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)    # image binaire
    else:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)     # Tkinter veut du RGB

    hauteur, largeur = image.shape[:2]
    echelle = min(largeur_max / largeur, hauteur_max / hauteur)
    nouvelle_largeur = int(largeur * echelle)
    nouvelle_hauteur = int(hauteur * echelle)
    image = cv2.resize(image, (nouvelle_largeur, nouvelle_hauteur))

    photo = ImageTk.PhotoImage(Image.fromarray(image))
    etiquette.configure(image=photo, text="",
                        width=nouvelle_largeur, height=nouvelle_hauteur)
    etiquette.image = photo     # garder une référence, sinon l'image disparaît


def mettre_a_jour_historique():
    tableau.delete(*tableau.get_children())
    for plaque, entree, sortie, duree in lire_historique():
        if sortie is None:
            sortie = "-"
        if duree is None:
            duree = "-"
        tableau.insert("", "end", values=(plaque, entree, sortie, duree))
    texte_compteur.set("Véhicules présents : " + str(compter_presents()))


def charger_image():
    global image_courante

    chemin = filedialog.askopenfilename(
        filetypes=[("Images", "*.jpg *.jpeg *.png")])
    if chemin == "":
        return

    # imdecode + fromfile : marche aussi avec des accents dans le chemin (Windows)
    image = cv2.imdecode(np.fromfile(chemin, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        messagebox.showerror("Erreur", "Image introuvable ou illisible")
        return

    image_courante = image
    texte_plaque.set("")
    etiquette_plaque.configure(image="", text="Plaque", width=40, height=6)
    setattr(etiquette_plaque, "image", None)

    plaque, rectangle = trouver_plaque(image)

    if plaque is None:
        afficher(image, etiquette_image, 640, 400)
        texte_statut.set("Plaque non trouvée : utilisez « Marquer la plaque à la main »")
        return

    lire_la_plaque(image, rectangle)


def marquer_a_la_main():
    # Si la détection automatique se trompe : on dessine le rectangle à la souris
    if image_courante is None:
        messagebox.showwarning("Attention", "Chargez d'abord une image")
        return

    # Réduire l'image pour qu'elle tienne à l'écran
    echelle = min(1.0, 900 / image_courante.shape[1], 600 / image_courante.shape[0])
    petite = cv2.resize(image_courante, None, fx=echelle, fy=echelle)

    texte_statut.set("Dessinez un rectangle autour de la plaque, puis appuyez sur ENTRÉE")
    fenetre.update()

    x, y, largeur, hauteur = cv2.selectROI("Dessinez la plaque (ENTREE = valider, C = annuler)",
                                           petite, False)
    cv2.destroyAllWindows()

    if largeur == 0 or hauteur == 0:
        texte_statut.set("Aucune zone choisie")
        return

    # Revenir aux coordonnées de l'image d'origine
    rectangle = (int(x / echelle), int(y / echelle),
                 int(largeur / echelle), int(hauteur / echelle))
    lire_la_plaque(image_courante, rectangle)


def lire_la_plaque(image, rectangle):
    # Marque la plaque, l'améliore, la lit avec l'OCR et remplit le champ
    x, y, largeur, hauteur = rectangle
    plaque = image[y:y + hauteur, x:x + largeur]

    # Marquer la plaque avec un rectangle rouge
    image_marquee = image.copy()
    cv2.rectangle(image_marquee, (x, y), (x + largeur, y + hauteur), (0, 0, 255), 3)
    afficher(image_marquee, etiquette_image, 640, 400)

    # Améliorer la plaque et l'afficher
    binaire = ameliorer_plaque(plaque)
    afficher(binaire, etiquette_plaque, 300, 100)

    # Lecture OCR (peut prendre quelques secondes)
    texte_statut.set("Lecture de la plaque en cours...")
    fenetre.update()

    # On essaie l'image améliorée, puis la plaque d'origine
    plaque_propre = None
    for essai in [binaire, plaque]:
        texte_brut = lire_plaque(essai)
        plaque_propre = nettoyer_plaque(texte_brut)
        if plaque_propre is not None:
            break

    if plaque_propre is None:
        texte_plaque.set("")
        texte_statut.set("Lecture incertaine : corrigez la plaque à la main")
    else:
        texte_plaque.set(plaque_propre)
        texte_statut.set("Plaque lue : vérifiez-la (sinon « Marquer la plaque à la main »)")


def bouton_entree():
    plaque = texte_plaque.get().strip()
    if plaque == "":
        messagebox.showwarning("Attention", "Aucune plaque à enregistrer")
        return

    statut = enregistrer_entree(plaque)
    if statut == "deja_present":
        messagebox.showwarning("Attention", "Ce véhicule est déjà dans le parking")
    else:
        texte_statut.set("Entrée enregistrée : " + plaque)
    mettre_a_jour_historique()


def bouton_sortie():
    plaque = texte_plaque.get().strip()
    if plaque == "":
        messagebox.showwarning("Attention", "Aucune plaque à enregistrer")
        return

    statut, duree = enregistrer_sortie(plaque)
    if statut == "aucune_entree":
        messagebox.showwarning("Attention", "Aucune entrée trouvée pour cette plaque")
    else:
        texte_statut.set("Sortie enregistrée : " + plaque)
        messagebox.showinfo("Sortie", "Durée de stationnement : " + str(duree) + " minutes")
    mettre_a_jour_historique()


# ---------- Construction de la fenêtre ----------
creer_table()

fenetre = tk.Tk()
fenetre.title("Parking intelligent")

texte_plaque = tk.StringVar()
texte_statut = tk.StringVar(value="Chargez une image pour commencer")
texte_compteur = tk.StringVar()

# Ligne 0 : les boutons
cadre_boutons = tk.Frame(fenetre)
cadre_boutons.grid(row=0, column=0, columnspan=2, sticky="w", padx=10, pady=10)
ttk.Button(cadre_boutons, text="Charger une image", command=charger_image).pack(side="left", padx=5)
ttk.Button(cadre_boutons, text="Marquer la plaque à la main", command=marquer_a_la_main).pack(side="left", padx=5)
ttk.Button(cadre_boutons, text="Enregistrer ENTRÉE", command=bouton_entree).pack(side="left", padx=5)
ttk.Button(cadre_boutons, text="Enregistrer SORTIE", command=bouton_sortie).pack(side="left", padx=5)

# Ligne 1 à gauche : l'image avec la plaque marquée
etiquette_image = tk.Label(fenetre, text="Aucune image", bg="#222222", fg="white",
                           width=80, height=24)
etiquette_image.grid(row=1, column=0, padx=10, pady=5)

# Ligne 1 à droite : plaque découpée, texte de la plaque, messages
cadre_droite = tk.Frame(fenetre)
cadre_droite.grid(row=1, column=1, sticky="n", padx=10, pady=5)

etiquette_plaque = tk.Label(cadre_droite, text="Plaque", bg="#222222", fg="white",
                            width=40, height=6)
etiquette_plaque.pack(pady=5)

tk.Label(cadre_droite, text="Plaque détectée (modifiable) :").pack(anchor="w", pady=(15, 0))
tk.Entry(cadre_droite, textvariable=texte_plaque, font=("Arial", 18),
         width=16, justify="center").pack(pady=5)

tk.Label(cadre_droite, textvariable=texte_statut, wraplength=280,
         fg="#1F3A5F").pack(pady=10)
tk.Label(cadre_droite, textvariable=texte_compteur,
         font=("Arial", 12, "bold")).pack(pady=10)

# Ligne 2 : le tableau de l'historique
colonnes = ("plaque", "entree", "sortie", "duree")
tableau = ttk.Treeview(fenetre, columns=colonnes, show="headings", height=8)
tableau.heading("plaque", text="Plaque")
tableau.heading("entree", text="Heure d'entrée")
tableau.heading("sortie", text="Heure de sortie")
tableau.heading("duree", text="Durée (min)")
for colonne in colonnes:
    tableau.column(colonne, width=180, anchor="center")
tableau.grid(row=2, column=0, columnspan=2, padx=10, pady=10, sticky="ew")

mettre_a_jour_historique()
fenetre.mainloop()
