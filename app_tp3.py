import cv2

# Lecture de l'image de la plaque
image = cv2.imread("plaque.png")

# Vérifier que l'image a bien été chargée
if image is None:
    print("Image introuvable")

else:
    # 1. Conversion en niveaux de gris
    gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 2. Agrandir l'image (x2) pour aider l'OCR à lire les petits caractères
    agrandie = cv2.resize(gris, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    # 3. Améliorer le contraste avec CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contraste = clahe.apply(agrandie)

    # 4. Réduire le bruit tout en gardant les contours nets
    sans_bruit = cv2.bilateralFilter(contraste, 9, 75, 75)

    # 5. Binarisation : noir et blanc uniquement (seuil automatique avec Otsu)
    _, binaire = cv2.threshold(sans_bruit, 0, 255,
                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 6. Les plaques tunisiennes sont noires avec des caractères blancs.
    # L'OCR lit mieux du texte noir sur fond blanc : on inverse si l'image est surtout noire
    pourcentage_blanc = cv2.countNonZero(binaire) / binaire.size
    if pourcentage_blanc < 0.5:
        binaire = cv2.bitwise_not(binaire)

    # Affichage de chaque étape pour voir l'effet du traitement
    cv2.imshow("Originale", image)
    cv2.imshow("Niveaux de gris", gris)
    cv2.imshow("Contraste", contraste)
    cv2.imshow("Binaire", binaire)
    cv2.waitKey(0)

    # Sauvegarder l'image finale pour l'étape suivante (OCR)
    cv2.imwrite("plaque_binaire.png", binaire)
    
cv2.destroyAllWindows()
