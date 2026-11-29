import cv2
import easyocr

# Chargement du lecteur OCR : arabe + anglais
# (les modèles sont téléchargés automatiquement la première fois)
lecteur = easyocr.Reader(["ar", "en"])

# On compare la lecture AVANT et APRÈS amélioration de l'image
# plaque.png = plaque découpée (etape2) ; plaque_binaire.png = après app_tp3.py
fichiers = ["plaque.png", "plaque_binaire.png"]

for nom_fichier in fichiers:
    image = cv2.imread(nom_fichier)

    # Vérifier que l'image a bien été chargée
    if image is None:
        print(nom_fichier, ": image introuvable")

    else:
        # Lecture des caractères : chaque résultat contient
        # le cadre du texte, le texte lu et la confiance (0 à 1)
        resultats = lecteur.readtext(image)

        print("-----", nom_fichier, "-----")

        morceaux = []
        for cadre, texte, confiance in resultats:
            print("Texte :", texte, "| Confiance :", round(confiance, 2))
            morceaux.append(texte)

        # Assembler tous les morceaux en un seul texte brut
        texte_brut = " ".join(morceaux)

        if texte_brut == "":
            print("Aucun texte lu")
        else:
            print("Texte brut :", texte_brut)
