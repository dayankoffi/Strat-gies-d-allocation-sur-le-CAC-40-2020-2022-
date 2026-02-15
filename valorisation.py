import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Charger les données

CAC = np.load("dataExamen.npz", allow_pickle=True)
mPrice = CAC['mPrice']
vDates = CAC['vDates']
aNames = CAC['aNames']

# Traiter les valeurs manquantes

df_price = pd.DataFrame(mPrice, columns=aNames, index=vDates)

#Pour chaque valeur manquante, le code récupère la dernière valeur valide connue située au-dessus (dans la même colonne) et la propage vers le bas.
df_price.fillna(method='ffill', inplace=True) 
df_price.fillna(method= 'bfill', inplace = True) # pour les valeurs qui sont resté vide en tout début de case, on recupere la prochaine valeur valide situé en dessous

mPrice = df_price.values


print(type(mPrice))
mPrice = mPrice.astype(float)

print("valeur manquante :" ,np.isnan(mPrice).sum())

mret = (mPrice[1:, :] / mPrice[:-1, :]) - 1
print("Rendement :", mret)

print(mPrice.shape)

# Moyennes et covariance
mu = np.mean(mret, axis=0)

print("rendement attendu des actifs", mu)
Sigma = np.cov(mret.T)

print("--------------------------------------------------------")

print("Matrice de covariance :",Sigma)



N = 40                                 #Nombre d'actif
ones = np.ones(N)
inv_Sigma = np.linalg.inv(Sigma)

Rf = 0.0194                     #taux sans risque : EUR 3M

""""-------------------------------------------------------------- portefeuille globale de variance minimum---------------------------------------------------------- """



w_gmv = inv_Sigma @ ones / (ones.T @ inv_Sigma @ ones)
print("Poids du portefeuille globale minimum variance")
print("-----------------------------------------------------------------")

mu_gmv = w_gmv @ mu
print("Rendement attendu du portefeuille GMV :", mu_gmv)
print("----------------------------------------------------------------")

sigma_gmv = np.sqrt(w_gmv.T @ Sigma @ w_gmv)
print("Volatilité du portefeuille GMV", sigma_gmv)
print("-----------------------------------------------------------------")


# Annualisation 
mu_annuel_gmv = mu_gmv * 252
sigma_annuel_gmv = sigma_gmv * np.sqrt(252)

print(f"Rendement attendu annualisé : {mu_annuel_gmv:.2%}") #on affiche le resultat en pourcentage
print(f"Volatilité annualisée :       {sigma_annuel_gmv:.2%}")

print("-----------------------------------------------------------------")

sharpe_gmv = mu_annuel_gmv - Rf/ sigma_annuel_gmv if sigma_annuel_gmv != 0 else 0
print("Sharpe du portefeuille GMV")
print("-----------------------------------------------------------------")


#graphique poids GMV

# on a aNames qui est en array et non en caractère (str), pour afficher le graph on doit le transformer 
# et selectionner les derniers noms de chaque actifs

labels = [n[-1] if isinstance(n, np.ndarray) else n for n in aNames] #pour une meilleur visualisation on selectionne les derniers noms des actifs

plt.figure(figsize= (12,5))
plt.bar(labels,w_gmv)
plt.xticks(rotation=90)
plt.ylabel("Poids GMV")
plt.title("Poids du portefeuille de variance minimale (GMV)")
plt.tight_layout()
plt.show()

#Graphique  Rendement VS Volatilité

plt.figure(figsize=(8,5))
plt.scatter(sigma_annuel_gmv * 100, mu_annuel_gmv * 100, color='red', s=100)
plt.xlabel("Volatilité (%)")
plt.ylabel("Rendement attendu(%)")
plt.title("Portefeuille GMV : Rendement annualisé vs Volatilité annualisé")
plt.grid(True)
plt.show()

""" ---------------------------------------------------------------Portefeuille équipondéré--------------------------------------------------------------------------"""



w_eq = ones / N
print("Poids des actifs du portefeuille équipndéré")
print("-----------------------------------------------------------------")

mu_eq = w_eq @ mu
print("Rendement du portefeuille équipondéré :", mu_eq)
print("-----------------------------------------------------------------")

sigma_eq = np.sqrt(w_eq.T @ Sigma @ w_eq)
print("Volatilité  du portefeuille équipondéré :", sigma_eq)
print("-----------------------------------------------------------------")

# Annualisation 

mu_annuel_eq = mu_eq * 252
sigma_annuel_eq = sigma_eq * np.sqrt(252)

print(f"Rendement attendu annualisé : {mu_annuel_eq:.2%}")
print("-----------------------------------------------------------------")

print(f"Volatilité annualisée :       {sigma_annuel_eq:.2%}")
print("-----------------------------------------------------------------")

sharpe_eq = mu_annuel_eq - Rf/ sigma_annuel_eq if sigma_annuel_eq != 0 else 0
print("Sharpe du portefeuille équipondéré :", sharpe_eq)
print("-----------------------------------------------------------------")

plt.figure(figsize=(12,5))
plt.bar(labels, w_eq)
plt.xticks(rotation=90)
plt.ylabel("Poids  équipondéré")
plt.title(f"Portefeuille équipondéré")
plt.tight_layout()
plt.show()

plt.figure(figsize= (12,8))
plt.scatter(mu_annuel_eq * 100,sigma_annuel_eq *100, color = "Black", s = 100)
plt.xlabel("Volatilité (%)")
plt.ylabel("Rendement (%)")
plt.title(" Portefeuille équipondéré : Rendement annualisé VS Volatilité annualisé")
plt.grid(True)
plt.show()

""" ------------------------------------------------------Portefeuille Mean-Variance avec cible annuelle 5% ---------------------------------------------------------"""


#  On définit la cible annuelle

target_annuel = 0.10  # 10% par an

target_daily = 0.10 / 252  # Annualisé à quotidien 

A = ones @ inv_Sigma @ ones
B = ones @ inv_Sigma @ mu
C = mu @ inv_Sigma @ mu
D = A * C - B ** 2

w_mv = ((C - B * target_daily) / D) * (inv_Sigma @ ones) + ((A * target_daily - B) / D) * (inv_Sigma @ mu)

mu_mv = w_mv @ mu
sigma_mv = np.sqrt(w_mv.T @ Sigma @ w_mv)

print("Rendement attenndu portefeuille MV :", mu_mv)
print("-----------------------------------------------------------------")
print("Volatilité attendu portefeuille MV :", sigma_mv)
print("-----------------------------------------------------------------")

# Annualisation 

mu_annuel_mv = mu_mv * 252
sigma_annuel_mv = sigma_mv * np.sqrt(252)

print(f"Rendement attendu annualisé MV: {mu_annuel_mv:.2%}")
print("-----------------------------------------------------------------")
print(f"Volatilité annualisée MV:       {sigma_annuel_mv:.2%}")

sharpe_mv = mu_annuel_mv - Rf / sigma_annuel_mv if sigma_annuel_mv != 0 else 0
print("Sharpe du portefeuille MV:", sharpe_mv)
print("-----------------------------------------------------------------")



# Graphique des poids

plt.figure(figsize=(12,5))
plt.bar(labels, w_mv)
plt.xticks(rotation=90)
plt.ylabel("Poids Mean-Variance")
plt.title(f"Portefeuille Mean-Variance (Rendement cible (%) = {target_annuel * 100})")
plt.tight_layout()
plt.show()

# Graphique Rendement vs Volatilité

plt.figure(figsize=(8,5))
plt.scatter(sigma_annuel_mv * 100, mu_annuel_mv * 100, color='blue', s=100)
plt.xlabel("Volatilité (%)")
plt.ylabel("Rendement attendu (%)")
plt.title("Portefeuille Mean-Variance : Rendement vs Volatilité")
plt.grid(True)
plt.show()

"""---------------------------------------------- Simulation du portefeuille Mean Variance avec plusieurs cible-------------------------------------------------------"""


# Nombre de jours de trade dans une année
NS = 252 

target_returns = np.linspace(mu.min(), mu.max(), 100)
sigmas_front = []
mus_front = []

for tr in target_returns:
    w = ((C - B * tr) / D) * (inv_Sigma @ ones) + ((A * tr - B) / D) * (inv_Sigma @ mu)
    
    # 1. Annualisation du rendement 
    mus_front.append(w @ mu * NS)
    
    # 2. Annualisation de la volatilité 
    sigmas_front.append(np.sqrt(w.T @ Sigma @ w) * np.sqrt(NS))

plt.figure(figsize=(8,5))

# Courbe frontière efficiente avec données annualisées
plt.plot(sigmas_front, mus_front, color='blue', lw=2, label='Frontière Efficiente (Annualisée)')
plt.title("Simulation du portefeuille Mean-Variance (Valeurs Annualisées)")
plt.xlabel("Volatilité annuelle (Écart-type)")
plt.ylabel("Rendement attendu annuel")
plt.legend()
plt.grid(True)
plt.show()


data = {
    "Portefeuille": ["GMV", "Équipondéré", "Mean-Variance"],
    "Rendement (%)": [mu_annuel_gmv * 100, mu_annuel_eq *100, mu_annuel_mv * 100],
    "Volatilité (%)": [sigma_annuel_gmv * 100, sigma_annuel_eq * 100, sigma_annuel_mv * 100],
    "sharpe": [sharpe_eq ,sharpe_mv,sharpe_gmv]
}
df_summary = pd.DataFrame(data)

print(df_summary)
print("-----------------------------------------------------------------")


plt.figure(figsize=(8,5))
plt.scatter(sigma_annuel_gmv * 100, mu_annuel_gmv * 100, color='red', s=150, label='GMV')
plt.scatter(sigma_annuel_eq * 100, mu_annuel_eq * 100, color='black', s=150, label='Équipondéré')
plt.scatter(sigma_annuel_mv * 100, mu_annuel_mv * 100, color='blue', s=150, label='Mean-Variance')
plt.xlabel("Volatilité annualisé (%)")
plt.ylabel("Rendement attendu annualisé (%)")
plt.title("Comparaison des portefeuilles CAC 40")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()


#tableau de performance pour ma fiche

plt.figure(figsize=(8,3))
plt.axis('off')

table = plt.table(
    cellText=df_summary.round(4).values,
    colLabels=df_summary.columns,
    loc='center'
)

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 1.2)

plt.title("Tableau de Performance des Portefeuilles")
plt.tight_layout()

plt.savefig("Tableau_Performance_Portefeuilles.png", dpi=300, bbox_inches='tight')
plt.show()