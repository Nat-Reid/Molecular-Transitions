import numpy as np
import matplotlib.animation as anim
import matplotlib.pyplot as plt

from experiments.path_initialization import find_local_minima_scipy, torus_shortest_path, add_nan_breaks, xyz0, adp
from modules.path_minimizers import neb_henkelman
from modules.alanine_dipeptide import rotate_positions_phi_psi, ADPpotential, ADPforces
from modules.potentials import Potential

FRAMES = 100
FPS = 20
lin = np.linspace(-np.pi,np.pi,50)

def animate_neb(
        paths=[None],
        frames=FRAMES,
        interval=1000//FPS,
        minimizer = neb_henkelman,
        potential = #TODO,
        filename = None
    ):
    fig, ax = plt.subplots()

    X, Y = np.meshgrid(lin,lin)
    plt.contourf(X, Y, Z, levels=60)


    ax.set_aspect("equal")
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)

    # One set of artists per path, each in its own color
    colors = plt.cm.tab10(np.arange(len(paths)) % 10)
    lines, balls, lines_zoom, balls_zoom = [], [], [], []
    for c in colors:
        line, = ax.plot([], [], color=c, lw=1.5)
        lines.append(line)
        balls.append(ax.scatter([], [], s=35, color=c, zorder=3))

    # Animation state: independent copies so the caller's arrays aren't touched
    current_paths = [p.copy() for p in paths]

    def draw():
        for i, p in enumerate(current_paths):
            lines[i].set_data(p[0], p[1])
            balls[i].set_offsets(p.T)
        return (*lines, *balls)

    def init():
        return draw()

    def animate(frame):
        for i in range(len(current_paths)):
            current_paths[i] = minimizer(current_paths[i], ADPPhiPsi)
        return draw()

    animation = anim.FuncAnimation(
        fig,
        animate,
        init_func=init,
        frames=frames,
        interval=interval,
        blit=True,
        repeat=False
    )

    if filename:
        writer = anim.FFMpegWriter(fps=1000//interval)
        animation.save(filename, writer=writer)

    plt.show()
    return animation

if __name__ == "__main__":
    Z = np.loadtxt('Z_1.txt')
    minima_indices = find_local_minima_scipy(Z)
    # Don't know why I need to flip order but I do
    minima = np.array((lin[minima_indices[1]],lin[minima_indices[0]])).T
    paths_by_angle = []
    for i in range(len(minima)):
        for j in range(i+1, len(minima)):
            paths_by_angle.append(torus_shortest_path(*minima[i],*minima[j]))

    
    # paths = [[rotate_positions_phi_psi(*p, xyz0,adp.topology) for p in paths]]
    

    
