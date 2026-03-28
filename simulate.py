"""
Tidal Disruption Simulation — 'Oumuamua Formation Scenario
===========================================================
Simulates a rubble-pile body on a close hyperbolic flyby past a star,
watching it tidally stretch and fragment.

Inspired by: Zhang & Lin (2020), Nature Astronomy, 4, 852–860.
"Tidal fragmentation as the origin of 1I/2017 U1 ('Oumuamua)."

Known limitations:
  - Gravity-only binding (no contact forces, friction, or cohesion)
  - No soft-sphere / SSDEM physics (unlike PKDGRAV)
  - No thermal model or crust formation
  - Planar approximation: all particles initialized in the XY plane,
    z-velocities zeroed; acceptable for visualization purposes
  - Roche disruption threshold differs from real rubble piles with friction
"""

import rebound
import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless backend — change to "TkAgg" if you want live preview
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import time

# =============================================================================
# KEY PARAMETERS — tweak here
# =============================================================================
N_PARTICLES    = 200          # rubble-pile resolution — cheap with USE_SELF_GRAVITY=False
PERIAPSIS_AU   = 0.01         # periapsis distance [AU]  (Roche limit ~0.01 AU)
ECCENTRICITY   = 1.4          # hyperbolic eccentricity (>1)
BODY_RADIUS_KM = 2.0          # parent body radius [km]
BODY_DENSITY   = 500.0        # bulk density [kg/m³] (~low-density comet)
SOFTENING_M    = 200.0        # gravitational softening length [m]
SETTLING_TFRAC = 2.0          # settling duration in units of internal free-fall time (0 = skip)
SETTLING_DAMP  = 0.95         # velocity damping per sub-step (<1 drains KE)
USE_SELF_GRAVITY = False       # True = rubble particles attract each other (realistic but slow O(N²))
                               # False = test-particle mode: each piece feels only the star (fast O(N))
                               #   Tidal stretching is still physically correct — disruption at periapsis
                               #   is dominated by differential stellar gravity, not self-gravity.
                               #   Settling still runs to produce realistic initial positions.
N_SNAPSHOTS    = 500          # total animation frames
FPS            = 30           # output framerate
OUTPUT_FILE    = "disruption.mp4"   # set to "disruption.gif" for GIF output
COLOR_MODE     = "index"      # "index" = rainbow by original position (shows which part goes where)
                               # "stretch" = plasma by distance from COM (shows elongation)

# =============================================================================
# UNIT CONVERSIONS & DERIVED QUANTITIES
# =============================================================================
AU_TO_M   = 1.496e11          # metres per AU
M_SUN     = 1.989e30          # kg
G_SI      = 6.674e-11         # m³ kg⁻¹ s⁻²
KM_TO_AU  = 1.0 / 1.496e8    # 1 km in AU

body_radius_au = BODY_RADIUS_KM * KM_TO_AU
softening_au   = SOFTENING_M / AU_TO_M

# Total mass of rubble pile [kg] → [solar masses]
body_volume_m3  = (4.0 / 3.0) * np.pi * (BODY_RADIUS_KM * 1e3) ** 3
body_volume_au3 = (4.0 / 3.0) * np.pi * body_radius_au ** 3
body_mass_kg    = BODY_DENSITY * body_volume_m3
body_mass_msun  = body_mass_kg / M_SUN
particle_mass   = body_mass_msun / N_PARTICLES

# Internal free-fall time: t_ff = sqrt(3π / (32 G ρ))  [yr]
# ρ in M☉/AU³ = body_mass_msun / body_volume_au3
body_density_au = body_mass_msun / body_volume_au3
G_au_yr2        = 4.0 * np.pi ** 2   # G in AU³ yr⁻² M☉⁻¹
t_ff_yr         = np.sqrt(3.0 * np.pi / (32.0 * G_au_yr2 * body_density_au))

# Roche limit for reference [AU]  (d_roche = R_star * (2 M_star/M_body)^(1/3) simplified)
roche_au = 1.26 * (M_SUN / body_mass_kg) ** (1.0 / 3.0) * (body_radius_au)
# More practical: for a self-gravitating fluid body around a solar mass star
roche_practical_au = PERIAPSIS_AU   # we just note we're at / inside it

print(f"Body mass:         {body_mass_kg:.3e} kg")
print(f"Body radius:       {BODY_RADIUS_KM} km  ({body_radius_au:.3e} AU)")
print(f"Particle mass:     {particle_mass:.3e} M☉ each")
print(f"Softening length:  {SOFTENING_M} m  ({softening_au:.3e} AU)")
print(f"Free-fall time:    {t_ff_yr*365.25*24:.2f} hrs  ({t_ff_yr:.4e} yr)")
print(f"Settling duration: {SETTLING_TFRAC} × t_ff = {SETTLING_TFRAC*t_ff_yr*365.25*24:.2f} hrs")
print(f"Periapsis:         {PERIAPSIS_AU} AU")
print(f"Eccentricity:      {ECCENTRICITY}")

# =============================================================================
# HYPERBOLIC ORBIT SETUP
# =============================================================================
# Semi-major axis (negative for hyperbola)
# a = r_peri / (e - 1)
a_hyp = -PERIAPSIS_AU / (ECCENTRICITY - 1.0)   # AU (negative)

# Start position: ~1 AU from star on inbound leg
# True anomaly at r = 1 AU from vis-viva / conic section:
#   r = a(1-e²) / (1 + e cos θ)  but for hyperbola a<0, use r = -a(e²-1)/(1+e cosθ)
r_start_au = 1.0
p_hyp = -a_hyp * (ECCENTRICITY ** 2 - 1.0)     # semi-latus rectum [AU]
cos_theta0 = (p_hyp / r_start_au - 1.0) / ECCENTRICITY
cos_theta0 = np.clip(cos_theta0, -1.0, 1.0)
theta0 = -np.arccos(cos_theta0)                  # negative → inbound

print(f"\nHyperbolic semi-major axis: {a_hyp:.4f} AU")
print(f"Starting true anomaly:      {np.degrees(theta0):.2f}°")
print(f"Starting distance:          {r_start_au} AU")

# =============================================================================
# RANDOM SPHERE INITIALIZATION
# =============================================================================
rng = np.random.default_rng(42)

def random_sphere(n, radius):
    """Return n points uniformly distributed inside a sphere of given radius."""
    # Rejection sampling for uniform volume distribution
    pts = []
    while len(pts) < n:
        batch = rng.uniform(-1, 1, (n * 2, 3))
        mask  = np.linalg.norm(batch, axis=1) <= 1.0
        pts.extend(batch[mask])
    pts = np.array(pts[:n]) * radius
    return pts

sphere_offsets = random_sphere(N_PARTICLES, body_radius_au)  # [AU], relative to COM

# Small dispersion velocities (~internal virial, very small)
v_internal_scale = 1e-8   # AU/yr — negligible, just seeds internal dynamics
v_offsets = rng.normal(0, v_internal_scale, (N_PARTICLES, 3))
v_offsets[:, 2] = 0.0     # keep planar

# Zero out z positions to keep motion planar
sphere_offsets[:, 2] = 0.0

# =============================================================================
# PRE-SETTLING — let the rubble pile relax under self-gravity before the flyby
# =============================================================================
# Without settling, particles start in a random (non-equilibrium) arrangement
# and immediately begin to collapse/oscillate chaotically.  Running the pile in
# isolation with velocity damping drains kinetic energy and produces a compact,
# gravitationally bound configuration that more closely resembles a real rubble pile.
#
# Physics note: pure N-body settling conserves energy (no dissipation), so the
# pile would just oscillate.  SETTLING_DAMP < 1 mimics inelastic collisions /
# surface friction that a real rubble pile would experience.

if SETTLING_TFRAC > 0:
    t_settle = SETTLING_TFRAC * t_ff_yr
    N_DAMP   = 60     # number of sub-steps; damping is applied once per sub-step
    dt_sub   = t_settle / N_DAMP

    print(f"\nPre-settling rubble pile for {t_settle*365.25*24:.1f} hrs "
          f"({SETTLING_TFRAC:.1f} × t_ff)  ...")

    sim_s = rebound.Simulation()
    sim_s.G                   = G_au_yr2
    sim_s.integrator          = "ias15"
    sim_s.softening           = softening_au
    sim_s.ri_ias15.epsilon    = 1e-6     # relaxed tolerance — fine for settling phase
    sim_s.dt                  = t_ff_yr * 0.005   # start at 0.5% of free-fall time

    for i in range(N_PARTICLES):
        sim_s.add(m=particle_mass,
                  x=sphere_offsets[i, 0], y=sphere_offsets[i, 1], z=0.0,
                  vx=v_offsets[i, 0],    vy=v_offsets[i, 1],    vz=0.0)
    sim_s.move_to_com()

    for step in range(N_DAMP):
        sim_s.integrate(sim_s.t + dt_sub)
        # Velocity damping: mimics inelastic inter-particle collisions
        for p in sim_s.particles:
            p.vx *= SETTLING_DAMP
            p.vy *= SETTLING_DAMP
        if (step + 1) % 15 == 0:
            pct = 100.0 * (step + 1) / N_DAMP
            # Measure compactness: RMS radius from COM
            ps  = sim_s.particles
            xs_ = np.array([p.x for p in ps])
            ys_ = np.array([p.y for p in ps])
            rms = np.sqrt(np.mean((xs_ - xs_.mean())**2 + (ys_ - ys_.mean())**2))
            print(f"  settling {pct:5.1f}%  t={sim_s.t/t_ff_yr:.2f} t_ff  "
                  f"RMS radius = {rms * AU_TO_M / 1e3:.3f} km")

    # Extract settled positions/velocities and recentre on COM
    ps  = sim_s.particles
    sx  = np.array([p.x  for p in ps]);  sy  = np.array([p.y  for p in ps])
    svx = np.array([p.vx for p in ps]);  svy = np.array([p.vy for p in ps])
    sx  -= sx.mean();   sy  -= sy.mean()
    svx -= svx.mean();  svy -= svy.mean()

    sphere_offsets[:, 0] = sx
    sphere_offsets[:, 1] = sy
    v_offsets[:, 0]      = svx
    v_offsets[:, 1]      = svy

    rms_final = np.sqrt(np.mean(sx**2 + sy**2))
    print(f"  Settling complete.  Final RMS radius = {rms_final * AU_TO_M / 1e3:.3f} km")
else:
    print("\nSkipping pre-settling (SETTLING_TFRAC = 0).")

# =============================================================================
# BUILD REBOUND SIMULATION
# =============================================================================
sim = rebound.Simulation()
sim.G = 4.0 * np.pi ** 2      # units: AU, yr, M☉  →  G = 4π²
sim.integrator = "ias15"      # adaptive timestep, handles close encounters
sim.dt = 1e-4                 # initial timestep [yr] — IAS15 adapts this; 1e-4 yr ≈ 53 min

# Add star
sim.add(m=1.0, x=0, y=0, z=0, vx=0, vy=0, vz=0)

# Add rubble-pile COM as a single test particle first to get orbital elements,
# then offset all particles relative to that COM orbit.
# We use rebound's built-in to set orbital elements for the COM.
sim_temp = rebound.Simulation()
sim_temp.G = 4.0 * np.pi ** 2
sim_temp.add(m=1.0)
sim_temp.add(
    m=body_mass_msun,
    a=a_hyp,
    e=ECCENTRICITY,
    f=theta0,          # true anomaly
    inc=0, Omega=0, omega=0
)
sim_temp.move_to_com()
com_p = sim_temp.particles[1]
com_x,  com_y,  com_z  = com_p.x,  com_p.y,  com_p.z
com_vx, com_vy, com_vz = com_p.vx, com_p.vy, com_p.vz

print(f"\nCOM start position: ({com_x:.4f}, {com_y:.4f}) AU")
print(f"COM start velocity: ({com_vx:.4f}, {com_vy:.4f}) AU/yr")

# Add all rubble particles to main sim.
# USE_SELF_GRAVITY=False → mass=0 (test particles): each particle feels only the star.
# In REBOUND, zero-mass particles get the correct stellar acceleration (a = G*M_star/r²)
# but exert no force on the star or each other — O(N) cost vs O(N²) for full gravity.
# Tidal disruption is still physically correct: differential stellar gravity IS the
# Roche mechanism; self-gravity only matters for re-aggregation after disruption.
m_flyby = particle_mass if USE_SELF_GRAVITY else 0.0
if not USE_SELF_GRAVITY:
    print("Test-particle mode: rubble masses set to 0 — integration will be fast.")

for i in range(N_PARTICLES):
    sim.add(
        m=m_flyby,
        x  = com_x  + sphere_offsets[i, 0],
        y  = com_y  + sphere_offsets[i, 1],
        z  = com_z  + sphere_offsets[i, 2],
        vx = com_vx + v_offsets[i, 0],
        vy = com_vy + v_offsets[i, 1],
        vz = 0.0,
    )

sim.move_to_com()

# Apply Plummer gravitational softening globally — this is the correct REBOUND parameter.
# particle.r is collision radius only and does NOT affect gravity.
# Without sim.softening, close particle pairs produce near-singular forces and
# force IAS15 to take infinitesimally small timesteps (simulation never finishes).
sim.softening          = softening_au
sim.ri_ias15.epsilon   = 1e-6    # relaxed from default 1e-9 — fine for visualization
                                  # default 1e-9 forces ~100-1000× more steps than needed here

print(f"\nTotal particles in sim: {sim.N} (1 star + {N_PARTICLES} rubble)")

# =============================================================================
# INTEGRATION — COLLECT SNAPSHOTS  (with disk cache to avoid re-running)
# =============================================================================
CACHE_FILE = "snapshots_cache.npz"   # set to "" to disable caching

import os
snapshots = []   # list of (t, x_arr, y_arr, com_x, com_y, r_com)

import hashlib, json
_param_fingerprint = hashlib.md5(json.dumps({
    "N": N_PARTICLES, "peri": PERIAPSIS_AU, "ecc": ECCENTRICITY,
    "r_km": BODY_RADIUS_KM, "rho": BODY_DENSITY,
    "soft": SOFTENING_M, "snap": N_SNAPSHOTS,
    "settle_t": SETTLING_TFRAC, "settle_d": SETTLING_DAMP,
    "self_grav": USE_SELF_GRAVITY,
}, sort_keys=True).encode()).hexdigest()[:10]

cache_valid = False
if CACHE_FILE and os.path.exists(CACHE_FILE):
    try:
        data = np.load(CACHE_FILE, allow_pickle=True)
        if str(data.get("fingerprint", "")) == _param_fingerprint and len(data["t"]) > 0:
            cache_valid = True
    except Exception:
        pass   # corrupted file — will re-integrate

if cache_valid:
    print(f"\nLoading snapshots from cache: {CACHE_FILE}  (fingerprint {_param_fingerprint})")
    for i in range(len(data["t"])):
        snapshots.append((data["t"][i], data["xs"][i], data["ys"][i],
                          data["com_x"][i], data["com_y"][i], data["r_com"][i]))
    print(f"Loaded {len(snapshots)} snapshots — skipping integration.")
else:
    if CACHE_FILE and os.path.exists(CACHE_FILE):
        print(f"\nCache invalid or parameters changed (fingerprint {_param_fingerprint}) — re-integrating.")
    def record_snapshot(sim):
        ps = sim.particles
        xs = np.array([ps[i].x for i in range(1, N_PARTICLES + 1)])
        ys = np.array([ps[i].y for i in range(1, N_PARTICLES + 1)])
        com_x = np.mean(xs)
        com_y = np.mean(ys)
        r_com = np.sqrt(com_x**2 + com_y**2)
        snapshots.append((sim.t, xs.copy(), ys.copy(), com_x, com_y, r_com))

    # Analytical time of flight for hyperbolic orbit — instant, no probe simulation needed
    print("\nCalculating flyby duration analytically...")

    def hyperbolic_time_from_peri(theta, a_hyp, ecc, GM):
        """Signed elapsed time from periapsis for a hyperbolic orbit.
        Uses hyperbolic Kepler equation: M_H = e*sinh(H) - H,  t = M_H / n
        """
        sqrt_fac = np.sqrt((ecc - 1.0) / (ecc + 1.0))
        H = 2.0 * np.arctanh(sqrt_fac * np.tan(theta / 2.0))
        M_H = ecc * np.sinh(H) - H
        n = np.sqrt(GM / abs(a_hyp) ** 3)
        return M_H / n

    GM_au_yr = 4.0 * np.pi ** 2          # G * M_sun [AU³ yr⁻²] in our unit system
    t_inbound  = hyperbolic_time_from_peri(theta0,  a_hyp, ECCENTRICITY, GM_au_yr)
    theta_out  = -theta0                  # symmetric exit true anomaly
    t_outbound = hyperbolic_time_from_peri(theta_out, a_hyp, ECCENTRICITY, GM_au_yr)
    t_max_est  = t_outbound - t_inbound

    print(f"Estimated flyby duration: {t_max_est:.4f} yr  ({t_max_est*365.25:.1f} days)")

    # Use denser sampling near periapsis (middle of integration)
    # Map via a sinh warp that clusters points near the midpoint (periapsis)
    def peri_dense_times(n, t_max, squeeze=2.5):
        u = np.linspace(-1, 1, n)
        w = np.sinh(squeeze * u) / np.sinh(squeeze)
        return (w + 1.0) / 2.0 * t_max

    t_samples = peri_dense_times(N_SNAPSHOTS, t_max_est)

    print(f"Integrating {N_SNAPSHOTS} snapshots...")
    t_start = time.time()

    record_snapshot(sim)   # t=0 snapshot

    for idx, t_target in enumerate(t_samples[1:], 1):
        sim.integrate(t_target, exact_finish_time=1)
        record_snapshot(sim)
        if idx % 10 == 0:
            elapsed = time.time() - t_start
            eta     = (elapsed / idx) * (N_SNAPSHOTS - idx)
            pct     = 100.0 * idx / N_SNAPSHOTS
            r_now   = snapshots[-1][5]
            phase   = ("inbound  " if r_now > 0.05 and sim.t < t_max_est / 2
                       else "PERIAPSIS" if r_now <= 0.05
                       else "outbound ")
            print(f"  [{pct:5.1f}%]  snap {idx:>4}/{N_SNAPSHOTS}  "
                  f"t={sim.t:.5f} yr  r={r_now:.4f} AU  "
                  f"phase={phase}  elapsed={elapsed:.1f}s  ETA={eta:.0f}s")

    print(f"Integration complete in {time.time()-t_start:.1f}s")
    print(f"Collected {len(snapshots)} snapshots")

# Save snapshot cache so rendering can be re-run without re-integrating
if CACHE_FILE:
    ts   = np.array([s[0] for s in snapshots])
    xs_  = np.array([s[1] for s in snapshots])
    ys_  = np.array([s[2] for s in snapshots])
    cxs  = np.array([s[3] for s in snapshots])
    cys  = np.array([s[4] for s in snapshots])
    rcs  = np.array([s[5] for s in snapshots])
    np.savez(CACHE_FILE, t=ts, xs=xs_, ys=ys_, com_x=cxs, com_y=cys, r_com=rcs,
             fingerprint=np.array(_param_fingerprint))
    print(f"Snapshot cache saved → {CACHE_FILE}")

# =============================================================================
# STORE INITIAL COM DISTANCES FOR COLORING
# =============================================================================
# initial positions relative to initial COM
t0, xs0, ys0, cx0, cy0, _ = snapshots[0]
init_offsets = np.sqrt((xs0 - cx0)**2 + (ys0 - cy0)**2)   # for stretch coloring
# For index coloring: normalize particle index 0..N-1 to [0,1]
index_colors = np.linspace(0, 1, N_PARTICLES)

# Compute trajectory of COM across all snapshots (for reference line)
traj_x = np.array([s[3] for s in snapshots])
traj_y = np.array([s[4] for s in snapshots])

# =============================================================================
# VISUALIZATION — FuncAnimation  (dynamic zoom + orbital inset)
# =============================================================================
print("\nBuilding animation...")

# --- Figure layout: main zoom panel + small orbital-overview inset ---
fig = plt.figure(figsize=(12, 8), facecolor="black")
# Main axes — leaves right margin for colorbar
ax = fig.add_axes([0.07, 0.08, 0.70, 0.88])
# Inset axes — top-right corner, shows the full hyperbolic orbit
ax_inset = fig.add_axes([0.79, 0.58, 0.19, 0.34])

# ---- Main axes style ----
ax.set_facecolor("black")
ax.set_aspect("equal", adjustable="box")
ax.tick_params(colors="white", labelsize=8)
ax.spines[:].set_color("#444")
ax.set_xlabel("x  [AU]", color="white", fontsize=9)
ax.set_ylabel("y  [AU]", color="white", fontsize=9)
ax.set_title("Tidal Disruption — 'Oumuamua Formation Scenario",
             color="white", pad=8, fontsize=11)

# ---- Inset axes style ----
ax_inset.set_facecolor("#080808")
ax_inset.tick_params(colors="#666", labelsize=5)
ax_inset.spines[:].set_color("#333")
ax_inset.set_title("orbit overview", color="#777", fontsize=6, pad=3)

# Draw full COM trajectory and star on inset
ax_inset.plot(traj_x, traj_y, color="#2a6a2a", lw=0.8, alpha=0.8)
ax_inset.scatter([0], [0], s=60, c="yellow", marker="*", zorder=5)
peri_theta = np.linspace(0, 2 * np.pi, 200)
ax_inset.plot(PERIAPSIS_AU * np.cos(peri_theta),
              PERIAPSIS_AU * np.sin(peri_theta),
              color="#883300", lw=0.5, ls="--", alpha=0.5)
ix_pad = max((traj_x.max() - traj_x.min()) * 0.12, 0.05)
iy_pad = max((traj_y.max() - traj_y.min()) * 0.12, 0.05)
ax_inset.set_xlim(traj_x.min() - ix_pad, traj_x.max() + ix_pad)
ax_inset.set_ylim(traj_y.min() - iy_pad, traj_y.max() + iy_pad)
# Moving position dot on inset (updated each frame)
inset_dot, = ax_inset.plot([], [], "o", ms=4, color="white", zorder=6)

# ---- Periapsis circle on main axes ----
ax.plot(PERIAPSIS_AU * np.cos(peri_theta),
        PERIAPSIS_AU * np.sin(peri_theta),
        color="#883300", lw=0.6, ls="--", alpha=0.5, zorder=2)

# ---- Star on main axes (simulation origin, always at 0,0) ----
ax.scatter([0], [0], s=350, c="yellow", marker="*", zorder=5,
           edgecolors="orange", linewidths=0.5)

# ---- Colormap ----
# Compute final max stretch for colorbar scale
final_xs, final_ys = snapshots[-1][1], snapshots[-1][2]
final_cx, final_cy = snapshots[-1][3], snapshots[-1][4]
max_final_dist = np.sqrt((final_xs - final_cx)**2 + (final_ys - final_cy)**2).max()

if COLOR_MODE == "stretch":
    cmap = plt.cm.plasma
    norm = Normalize(vmin=0, vmax=max_final_dist)
    sm   = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar_ax = fig.add_axes([0.80, 0.08, 0.02, 0.44])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Distance from COM [AU]", color="white", fontsize=8)
    cbar.ax.yaxis.set_tick_params(color="white", labelsize=7)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")
else:
    cmap = plt.cm.rainbow
    norm = Normalize(vmin=0, vmax=1)

# ---- Initial particle scatter ----
t0, xs0, ys0, cx0, cy0, r0 = snapshots[0]
c0 = init_offsets if COLOR_MODE == "stretch" else index_colors

# Larger dots — visible once zoom follows the cloud
scat = ax.scatter(xs0, ys0, c=c0, cmap=cmap, norm=norm,
                  s=18, alpha=0.9, zorder=4, linewidths=0)

# COM crosshair
com_dot, = ax.plot([cx0], [cy0], "w+", ms=9, mew=1.5, zorder=6)

# ---- HUD text ----
time_text = ax.text(0.02, 0.97, "", transform=ax.transAxes,
                    color="white",    fontsize=9, va="top", fontfamily="monospace")
dist_text = ax.text(0.02, 0.92, "", transform=ax.transAxes,
                    color="#aaaaff",  fontsize=9, va="top", fontfamily="monospace")
size_text = ax.text(0.02, 0.87, "", transform=ax.transAxes,
                    color="#ffcc44",  fontsize=9, va="top", fontfamily="monospace")
view_text = ax.text(0.02, 0.82, "", transform=ax.transAxes,
                    color="#88ff88",  fontsize=8, va="top", fontfamily="monospace")

# ---- Scale bar helper ----
AU_TO_KM = 1.496e8   # km per AU

def nice_scale(span_au):
    """Return (length_au, label) for a scale bar ~20% of the view width."""
    km = span_au * AU_TO_KM * 0.20
    # Round to nearest nice number
    for unit, suffix in [(1e6, "M km"), (1e3, "k km"), (1, "km"), (1e-3, "m")]:
        val = km / unit
        if val >= 0.5:
            rounded = 10 ** np.floor(np.log10(val))
            rounded *= round(val / rounded)
            return rounded * unit / AU_TO_KM, f"{rounded:.4g} {suffix}"
    return span_au * 0.2, ""

scale_line, = ax.plot([], [], color="white", lw=2, zorder=7)
scale_txt   = ax.text(0, 0, "", color="white", fontsize=7,
                      ha="center", va="bottom", fontfamily="monospace")

# ---- Arrow pointing toward star when star is off-screen ----
star_arrow = ax.annotate("★", xy=(0.5, 0.5), xycoords="axes fraction",
                         fontsize=9, color="yellow", ha="center", va="center",
                         visible=False)

def update(frame):
    t, xs, ys, cx, cy, r_com = snapshots[frame]

    # --- Particle colors ---
    if COLOR_MODE == "stretch":
        colors = np.sqrt((xs - cx)**2 + (ys - cy)**2)
    else:
        colors = index_colors
    scat.set_offsets(np.column_stack([xs, ys]))
    scat.set_array(colors)
    com_dot.set_data([cx], [cy])

    # --- Dynamic zoom: follow COM, fit to particle spread ---
    span_x = xs.max() - xs.min()
    span_y = ys.max() - ys.min()
    # Minimum view ~5 km so the body is always visible even when compact
    min_span = 5.0 / AU_TO_KM
    view_span = max(span_x, span_y, min_span) * 1.7   # 70% padding
    x0, x1 = cx - view_span / 2, cx + view_span / 2
    y0, y1 = cy - view_span / 2, cy + view_span / 2
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)

    # --- Scale bar (bottom-left, 20% of view width) ---
    bar_len, bar_label = nice_scale(view_span)
    bx = x0 + view_span * 0.05
    by = y0 + view_span * 0.04
    scale_line.set_data([bx, bx + bar_len], [by, by])
    scale_txt.set_position((bx + bar_len / 2, by + view_span * 0.015))
    scale_txt.set_text(bar_label)

    # --- Star arrow when star is off-screen ---
    star_in_view = (x0 < 0 < x1) and (y0 < 0 < y1)
    star_arrow.set_visible(not star_in_view)
    if not star_in_view:
        # Compute angle from COM to star and place arrow on axes edge
        angle = np.arctan2(-cy, -cx)
        ax_cx = 0.5 + 0.42 * np.cos(angle)
        ax_cy = 0.5 + 0.42 * np.sin(angle)
        star_arrow.set_position((np.clip(ax_cx, 0.05, 0.95),
                                 np.clip(ax_cy, 0.05, 0.95)))

    # --- Inset dot ---
    inset_dot.set_data([cx], [cy])

    # --- HUD ---
    days = t * 365.25
    time_text.set_text(f"t = {days:+.2f} days")
    dist_text.set_text(f"r = {r_com:.5f} AU  ({r_com * AU_TO_KM:.0f} km)")
    long_km  = max(span_x, span_y) * AU_TO_KM
    short_km = min(span_x, span_y) * AU_TO_KM + 1e-9
    aspect   = long_km / short_km
    size_text.set_text(f"cloud: {long_km:.3g} km long  aspect {aspect:.1f}:1")
    view_text.set_text(f"view:  {view_span * AU_TO_KM:.3g} km wide")

    return (scat, com_dot, time_text, dist_text, size_text, view_text,
            scale_line, scale_txt, star_arrow, inset_dot)

ani = animation.FuncAnimation(
    fig, update,
    frames=len(snapshots),
    interval=1000.0 / FPS,
    blit=False,   # must be False — axis limits change every frame
)

# =============================================================================
# EXPORT
# =============================================================================
print(f"Rendering animation → {OUTPUT_FILE}")
t_render = time.time()

if OUTPUT_FILE.endswith(".gif"):
    writer = animation.PillowWriter(fps=FPS)
else:
    writer = animation.FFMpegWriter(fps=FPS, bitrate=2000,
                                    extra_args=["-vcodec", "libx264",
                                                "-pix_fmt", "yuv420p"])

ani.save(OUTPUT_FILE, writer=writer, dpi=150)
print(f"Saved {OUTPUT_FILE}  ({time.time()-t_render:.1f}s render time)")
plt.close(fig)
print("Done.")
