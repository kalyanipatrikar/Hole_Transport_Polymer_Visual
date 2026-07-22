import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle
from scipy.stats import gaussian_kde
import sys

from parameters import N, sigma0, dt, beta, times, frames, kT
from simulator import allev, allC, allLL, Pr, Psite

# ============ CONFIGURATION OPTIONS ============
NUM_FRAMES = frames
USE_STRIDE = True
# ===============================================

t_max = Pr.shape[0]

if NUM_FRAMES is None or NUM_FRAMES >= t_max:
    frame_indices = np.arange(t_max)
    NUM_FRAMES = t_max
else:
    if USE_STRIDE:
        stride = t_max // NUM_FRAMES
        frame_indices = np.arange(0, t_max, stride)[:NUM_FRAMES]
    else:
        frame_indices = np.arange(NUM_FRAMES)

center    = N // 2
start_idx = center - 60
end_idx   = center + 60
n_states  = end_idx - start_idx

# ## Static energy data (1D, size N) ##########################################
E_s = allev[start_idx:end_idx]
C_s = allC[start_idx:end_idx]
L_s = allLL[start_idx:end_idx]

# ## Figure layout ############################################################
fig     = plt.figure(figsize=(14, 10))
ax_main = plt.subplot2grid((10, 10), (2, 0), colspan=7, rowspan=7)
ax_hist = plt.subplot2grid((10, 10), (2, 7), colspan=3, rowspan=7, sharey=ax_main)
ax_pop  = plt.subplot2grid((10, 10), (0, 0), colspan=7, rowspan=2, sharex=ax_main)
plt.subplots_adjust(hspace=0.1, wspace=0.1)

ax_main.set_xlabel('$\mathrm{Monomer \ Position} /N$', fontsize=20)
ax_main.set_ylabel('$E_m /k_BT$', fontsize=20)
ax_main.set_xlim(start_idx, end_idx)
ax_main.tick_params(labelsize=16)
ax_main.set_xticklabels([f'{x/N:.2f}' for x in ax_main.get_xticks()])
ax_main.set_xticks(ax_main.get_xticks()[:-1])

ax_pop.set_ylabel('$P_m^{state}$', fontsize=20)
ax_pop.set_xlim(start_idx, end_idx)
ax_pop.set_ylim(0, 0.5)
ax_pop.tick_params(labelbottom=False, labelsize=16)

ax_hist.set_xlabel('Density', fontsize=20)
ax_hist.tick_params(labelleft=False, labelsize=16)
ax_hist.yaxis.tick_right()

# ## Y-axis from static energies ##############################################
E_abs_max = max(abs(E_s.min()), abs(E_s.max()))
ax_main.set_ylim(-E_abs_max * 1.05, E_abs_max * 1.05)

# ## Static DOS from allev ####################################################
kde_avg   = gaussian_kde(allev, bw_method='silverman')
E_rng_avg = np.linspace(allev.min(), allev.max(), 500)
dens_avg  = kde_avg(E_rng_avg)
ax_hist.set_xlim(0, max(dens_avg) * 1.1)

# ## Rectangle height ########################################################
RECT_HEIGHT_DATA = None

# ## Red shading ##############################################################
_reds  = plt.cm.Reds
PR_MIN = 0.01

_RED_SHADES = [
    (0.01, 0.10, _reds(0.30)),
    (0.10, 0.30, _reds(0.60)),
    (0.30, 1.01, _reds(0.90)),
]

def red_color(p_val):
    for lo, hi, color in _RED_SHADES:
        if lo <= p_val < hi:
            return color
    return _RED_SHADES[-1][2]

# ## Artist containers ########################################################
rectangles = []
pop_bars   = None
hist_elems = []

time_text = fig.text(0.8, 0.8, '', ha='center', fontsize=20)


# ## init() ##################################################################─
def init():
    global rectangles, pop_bars, hist_elems, RECT_HEIGHT_DATA

    if RECT_HEIGHT_DATA is None:
        fig.canvas.draw()
        bbox = ax_main.get_window_extent()
        ymin_d, ymax_d = ax_main.get_ylim()
        mm_in_px = fig.dpi / 25.4
        RECT_HEIGHT_DATA = 3.0 * (ymax_d - ymin_d) / (bbox.height / mm_in_px)

    for a in rectangles:
        try: a.remove()
        except Exception: pass
    for a in hist_elems:
        try: a.remove()
        except Exception: pass
    if pop_bars is not None:
        for bar in pop_bars:
            try: bar.remove()
            except Exception: pass

    rectangles = []
    hist_elems = []

    # ## Static black lines (drawn once) ######################################
    for i in range(n_states):
        sc  = start_idx + i
        x_l = sc - L_s[i] / 2
        x_r = sc + L_s[i] / 2
        ax_main.plot([x_l, x_r], [E_s[i], E_s[i]], 'k-', linewidth=1.5, zorder=1)

        rect = Rectangle((0, 0), 0, RECT_HEIGHT_DATA,
                          facecolor='red', edgecolor='none', alpha=0, zorder=2)
        ax_main.add_patch(rect)
        rectangles.append(rect)

    # ## Population bars ######################################################
    x_pos    = np.arange(start_idx, end_idx)
    pop_bars = ax_pop.bar(x_pos, np.zeros(n_states), width=1.0,
                           color='red', alpha=0.7)
    ax_pop.set_ylim(0, 0.5)

    # ## Static DOS ##########################################################─
    ax_hist.fill_betweenx(E_rng_avg, 0, dens_avg, alpha=0.70, color='green')
    ax_hist.plot(dens_avg, E_rng_avg, color='darkgreen', linewidth=1.5)

    time_text.set_text('')

    return rectangles + list(pop_bars) + [time_text]


# ## update() ################################################################─
def update(frame_num):
    global hist_elems

    t   = frame_indices[frame_num]
    P_t = Pr[t, start_idx:end_idx]

    # ## Update rectangles ####################################################
    for i in range(n_states):
        prob = P_t[i]
        if prob < PR_MIN:
            rectangles[i].set_visible(False)
        else:
            sc  = start_idx + i
            x_l = sc - L_s[i] / 2
            rectangles[i].set_bounds(x_l,
                                      E_s[i] - RECT_HEIGHT_DATA / 2,
                                      L_s[i],
                                      RECT_HEIGHT_DATA)
            rectangles[i].set_facecolor(red_color(prob))
            rectangles[i].set_alpha(1.0)
            rectangles[i].set_visible(True)

    # ## Update population bars ##############################################─
    for bar, p in zip(pop_bars, P_t):
        bar.set_height(p)
        if p < PR_MIN:
            bar.set_facecolor(_reds(0.05))
        else:
            bar.set_facecolor(red_color(p))

    # ## Transport energy marker ##############################################
    for elem in hist_elems:
        try: elem.remove()
        except Exception: pass
    hist_elems = []

    transport_E = np.sum(allev * Pr[t]) / np.sum(Pr[t])
    hline = ax_hist.axhline(y=transport_E, color='red', linewidth=3, zorder=10)
    hist_elems.append(hline)

    time_text.set_text(f'$t/\\delta t$ = {t}')

    return rectangles + list(pop_bars) + hist_elems + [time_text]


# ## Animation ################################################################
print("Creating animation...")

anim = FuncAnimation(fig, update, init_func=init,
                     frames=NUM_FRAMES, interval=200,
                     blit=False, repeat=True)

output_file = 'Chain_transport.gif'
try:
    anim.save(output_file, writer=PillowWriter(fps=5))
except Exception as e:
    print(f"Error saving GIF: {e}")
    sys.exit(1)

plt.close()