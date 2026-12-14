import numpy as np

from modules.landscape import linear_mesh, Landscape, full_range_levels
from modules.phi_psi_potential import ADPPhiPsi

mesh = linear_mesh(np.array([[-np.pi,np.pi],[-np.pi,np.pi]]), 50)
# levels = full_range_levels(mesh, ADPPhiPsi)
# levels = np.linspace(-200,100,50)
# print(levels)

landscape = Landscape(ADPPhiPsi, "adp", mesh, 70)

import matplotlib.pyplot as plt
fig, ax = plt.subplots()

print('\n\nhellop\n\n')

landscape.plot_contour(ax, "Alanine_Dipeptide_Dihedral_Angle_Free_Energies_1.txt")
plt.show()