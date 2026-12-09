import numpy as np

#TODO: Make shape assertions?
def _get_tangents_henkelman(path, energies):
    dminus = path[:, 1:-1] - path[:, :-2]
    dplus = path[:, 2:] - path[:, 1:-1]

    eprev = energies[:-2]
    ecurr = energies[1:-1]
    enext = energies[2:]

    deplus = np.abs(enext - ecurr)
    deminus = np.abs(eprev - ecurr)

    dmax = np.maximum(deplus, deminus)
    dmin = np.minimum(deplus, deminus)

    tau = np.zeros_like(dminus)

    # Monotonically increasing energy
    increasing = (enext > ecurr) & (ecurr > eprev)
    tau[:, increasing] = dplus[:, increasing]

    # Monotonically decreasing energy
    decreasing = (enext < ecurr) & (ecurr < eprev)
    tau[:, decreasing] = dminus[:, decreasing]

    # Energy extrema
    extrema = ~(increasing | decreasing)

    forward_higher = enext > eprev

    tau[:, extrema & forward_higher] = (
        dplus[:, extrema & forward_higher] * dmax[extrema & forward_higher]
        + dminus[:, extrema & forward_higher] * dmin[extrema & forward_higher]
    )

    tau[:, extrema & ~forward_higher] = (
        dplus[:, extrema & ~forward_higher] * dmin[extrema & ~forward_higher]
        + dminus[:, extrema & ~forward_higher] * dmax[extrema & ~forward_higher]
    )

    return tau / np.maximum(
        np.linalg.norm(tau, axis=0, keepdims=True), 1e-12
    )

def neb_henkelman(path, potential):
    pass

# From Lee, Lee, Joung, Lee, and Brooks, 2016
def discrete_OM_action(path, potential):
        
    pass