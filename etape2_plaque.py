import cv2
import numpy as np

# Lecture de l'image envoyée (photo de la voiture)
image = cv2.imread("voiture.jpg")

# Vérifier que l'image a bien été chargée
if image is None:
    print("Image introuvable")

else:
    # 1. Ramener l'image à 800 pixels de large : les photos de téléphone sont
    #    énormes et faussaient les tests de taille
    echelle = 800 / image.shape[1]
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
        # Détection des bords, puis on épaissit un peu pour boucher les trous
        bords = cv2.Canny(gris, bas, haut)
        bords = cv2.dilate(bords, np.ones((3, 3), np.uint8))

        # Trouver toutes les formes fermées (contours)
        contours, _ = cv2.findContours(bords, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        # 3. Tester chaque contour : est-ce que ça ressemble à une plaque ?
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
                remplissage = cv2.contourArea(contour) / aire
                x, y, larg_rect, haut_rect = cv2.boundingRect(contour)

                # Test 4 : pas trop sombre (plaque noire avec caractères blancs : moyenne > 70)
                luminosite = cv2.mean(gris[y:y + haut_rect, x:x + larg_rect])[0]

                if remplissage > 0.6 and luminosite > 70:
                    # Score : une plaque contient beaucoup de bords (les caractères)
                    # et on préfère la plaque entière à un simple groupe de chiffres
                    zone = gris[y:y + haut_rect, x:x + larg_rect]
                    densite = np.mean(cv2.Canny(zone, 50, 150) > 0)
                    score = densite * remplissage * np.sqrt(aire)

                    if score > meilleur_score:
                        meilleur_score = score
                        meilleur_rectangle = (x, y, larg_rect, haut_rect)

    if meilleur_rectangle is None:
        print("Plaque non trouvée")

    else:
        # 4. Revenir aux coordonnées de la photo d'origine, découper et sauvegarder
        x, y, largeur, hauteur = [int(valeur / echelle) for valeur in meilleur_rectangle]
        plaque = image[y:y + hauteur, x:x + largeur]
        cv2.imwrite("plaque.png", plaque)

        # Marquer la plaque avec un rectangle vert
        cv2.rectangle(image, (x, y), (x + largeur, y + hauteur), (0, 255, 0), 4)

        print("Plaque trouvée et sauvegardée dans plaque.png")
        cv2.imshow("Plaque decoupee", plaque)

    # Affichage réduit (les photos de téléphone sont très grandes)
    cv2.imshow("Plaque marquee", cv2.resize(image, None, fx=echelle, fy=echelle))
    cv2.waitKey(0)

cv2.destroyAllWindows()