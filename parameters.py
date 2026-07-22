import numpy as np

kT = 0.0258     #kT in eV

times = 600     # Time steps for duration of simulation
N = 1000 		# Number of monomers. Keep N >= 200, higher for lower sigma0.

sigma0 = 2 *kT 	# Energy disorder in Polymer chains higher sigma0 --> energy differences are higher

alpha =0 *kT    # Mean of energy values
beta = 1 *kT 	# Coupling between monomers, higher beta --> more delocalised states
sigma_beta= 0

dt = 0.1 		# Integration time; Units nu0 inverse, nu0= 1. IMPORTANT: KEEP <0.5 nu0^-1

frames= 200     #Number of frames in gif

####Rates are according to miller Abrahms formula#################
def MA(dE):
    nu0= 1
    return nu0* (( np.exp(dE/kT) )* (dE<=0)+ (dE>0)*1 )