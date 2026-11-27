"""
Adding Gaussian noise to the virtual spacecraft data

"""
import numpy as np
from scipy import signal
from scipy.interpolate import CubicSpline
import pandas as pd 
import matplotlib.pyplot as plt

def noisy_resample(df , *,sigma=1.0, fs_high=16.0, dt_out=1.0, cutoff_frac=0.8,order=8,rng=None,return_high=False):
    """
    adding the gaussian noise to the magnetic field data
    then low pass filter on the data
    outputs: lowpass df + optionally the noisy B data
    """
    df_noisy = df.copy()
    rng = np.random.default_rng(rng)
    
    t = df_noisy["Timeframe"].to_numpy(float)

    B_cols = [c for c in df.columns if "_vg_B_" in c]
    B = df_noisy[B_cols].to_numpy(float) * 1e9         

    k = int(round(fs_high * dt_out))
    if not np.isclose(k, fs_high * dt_out):
        raise ValueError("weird number of points")

    #points between the 1 s samples
    n_gaps = int(round((t[-1] - t[0]) / dt_out))
    t_high = t[0] + np.arange(n_gaps * k + 1) / fs_high
    B_high = CubicSpline(t, B, axis=0)(t_high)

    #Gaussian noise
    B_high += sigma * rng.standard_normal(B_high.shape)

    # low-pass + reduction back to 1s 
    wc = cutoff_frac * (0.5 / dt_out)
    sos = signal.butter(order, wc, fs=fs_high, output="sos")
    B_f = signal.sosfiltfilt(sos, B_high, axis=0)
    t_out, B_out = t_high[::k], B_f[::k]

    if len(t_out) != len(t) or not np.allclose(t_out, t):
        raise ValueError("output times don't match Timeframe")

    df_noisy[B_cols] = B_out * 1e-9      

    if return_high:
        return df_noisy, t_high, B_high
    return df_noisy


def plot_compare(df, sc_names, sigma_nT=1.0, fs_high=16.0, seed=0, output_file="noise_comparison.png"):
    df_noisy, t_high, B_high = noisy_resample(df, sigma=sigma_nT, fs_high=fs_high,
                                              rng=seed, return_high=True)
    B_cols = [c for c in df.columns if "_vg_B_" in c]          # column order of B_high
    t = df["Timeframe"].to_numpy(float)

    fig, axes = plt.subplots(3, len(sc_names), figsize=(2.6 * len(sc_names), 6.5),
                             sharex=True, sharey="row", squeeze=False)
    for j, sc in enumerate(sc_names):
        cols = [f"{sc}_vg_B_{c}" for c in "xyz"]
        B  = df[cols].to_numpy() * 1e9                          
        B1 = df_noisy[cols].to_numpy() * 1e9                    
        Bh = B_high[:, [B_cols.index(c) for c in cols]]         

        for i, comp in enumerate("xyz"):
            ax = axes[i, j]
            ax.plot(t_high, Bh[:, i], color="0.8", lw=0.5, label=f"noisy {fs_high:g} Hz")
            ax.plot(t, B[:, i], "k", lw=1.5, label="original")
            ax.plot(t, B1[:, i], "C3", lw=1.2, label="noisy, filtered to 1 s")
            if j == 0:
                ax.set_ylabel(f"B{comp} [nT]")
            if i == 0:
                rms = np.sqrt(np.mean((B1 - B) ** 2, axis=0)).mean()
                ax.set_title(f"{sc}", fontsize=9)
            if i == 2:
                ax.set_xlabel("t [s]")
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle(f"Gaussian noise, sigma = {sigma_nT} nT at {fs_high:g} Hz", fontsize=10)
    fig.tight_layout()
    fig.savefig(output_file, dpi=150)
    return fig

if __name__ == "__main__":
    from config import tail_config
    cfg = tail_config()
    df = pd.read_csv(cfg.b_field_file)
    plot_compare(df, cfg.sc_names(), sigma_nT=1.0, fs_high=16.0, seed = 3)
    