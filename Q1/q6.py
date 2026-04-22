from scipy.stats import norm
import math

def normal_approximation(k: int, n: int, p: float):
    # Calcul des paramètres de la distribution normale
    mu = n * p
    sigma = math.sqrt(n * p * (1 - p))
    
    # Calcul de la probabilité avec correction de continuité
    # P(k-0.5 < X < k+0.5)
    p_lower = norm.cdf(k - 0.5, loc=mu, scale=sigma)
    p_upper = norm.cdf(k + 0.5, loc=mu, scale=sigma)
    
    return float(p_upper - p_lower)