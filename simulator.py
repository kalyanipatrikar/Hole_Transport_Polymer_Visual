import numpy as np
from parameters import N, sigma0, dt, alpha, beta, times, kT, MA

########################Functions########################################
def calculate_LL(eigenvector, sites, box_length):
    probability = eigenvector**2
    center_site = np.argmax(probability)
    delta = sites - center_site
    delta = np.where(delta >= 0.5*box_length, delta - box_length, delta)
    delta = np.where(delta < -0.5*box_length, delta + box_length, delta)
    variance = np.sum(probability * delta**2) - (np.sum(probability * delta))**2
    return 2.0 * np.sqrt(variance), center_site

def overlap_matrix(P):
    Qp = (np.roll(P.T, 1, axis=1))**2
    Qm = (np.roll(P.T, -1, axis=1))**2
    return Qp @ P**2 + Qm @ P**2 + (P**2).T @ (P**2)

######### diagonalise ###################################
sites = np.arange(N)
diagonal = np.random.normal(alpha, 1, N) * sigma0
off_diagonal = -beta * np.ones(N - 1)

H = np.diag(diagonal) + np.diag(off_diagonal, 1) + np.diag(off_diagonal, -1)
H[0, N-1] = -beta
H[N-1, 0] = -beta

eigenvalues, eigenvectors = np.linalg.eigh(H)

#################LL and Centers ###############################
allC = np.zeros(N)
allLL = np.zeros(N)
for s in range(N):
    allLL[s], allC[s] = calculate_LL(eigenvectors[:, s], sites, N)

order = np.argsort(allC)
eigenval = eigenvalues[order]
eigenvec = eigenvectors[:, order]
allC = allC[order]
allLL = allLL[order]
allev = eigenval / kT

#####################Simulation set up ########################################
valid = (allC >= N//2 - N//50) & (allC <= N//2 + N//50)
nc = np.where(valid)[0][np.argmax(eigenval[valid])]

J = overlap_matrix(eigenvec)
Edm = eigenval[:, None] - eigenval[None, :]
kall = MA(Edm)
k = kall * J
np.fill_diagonal(k, 0)

kout = np.sum(k, axis=0)

################Population####################################
Pr = np.zeros((times, N))
Psite = np.zeros((times, N))

Pr[0, nc] = 1
Psite[0] = np.sum(np.tile(Pr[0], (N, 1)) * eigenvec**2, axis=1)

for t in range(1, times):
    Pr[t] = Pr[t-1] - kout * Pr[t-1] * dt + k @ Pr[t-1] * dt
    Psite[t] = np.sum(np.tile(Pr[t], (N, 1)) * eigenvec**2, axis=1)