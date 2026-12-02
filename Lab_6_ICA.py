#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 11:46:51 2026

@author: owenjohnson
"""

# New Project Goals:
# Isolate artifacts in raw data using manual detection (visual) and describe it
# Use MNE Python functions to automate artifact detection and show noise
# Preprocess data for ICA (e.g. filtering low freq noise / drifts)
# Create basic ICA function utilizing fastica algorithm to use on preprocessed data
# Use beamforming to localize results
# Compare processed data result with non-processed and minimally processed data


# My tasks:
# Access Sample dataset in MNE Python
# Remove projections so noise is visible and for noise covariance used in whitening
# Identify Sources of Noise
# Manually Identify sources of noise in raw data
# Low pass filter to remove drift that worsens ICA fit
# Automate detection of artifacts using MNE Python and show effectiveness
# Scale data to unit variance
# whiten data with PCA and noise covariance to correct for varying sensor scale
# Use n number of first Principle Components for ICA
# Obtain unmixing matrix using ICA (FastICA algorithm)
# Use pseudoinverse to obtain mixing matrix
# Determine what Independent Components from ICA to exclude for artifact repair
# Exclude independent components determined above from mixing matrix
# Re-mix data usingf mixing matrix from above
# Apply function to data
# beamform unprocessed/minimally processed data and processed data
# compare results


# %%

# Accessing sample data

import os

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from mne.preprocessing import ICA, corrmap, create_ecg_epochs, create_eog_epochs

import mne


# obtaining raw data in .fif file
subject = "sub-002"
sample_data_folder = mne.datasets.sample.data_path()
sample_data_raw_file = (
    sample_data_folder / "MEG" / "sample" / "sample_audvis_raw.fif"
)

raw = mne.io.read_raw_fif(sample_data_raw_file)

# cropping and picking channels for speed
raw.crop(tmax=60.0).pick(picks=["mag", "eeg", "stim", "eog"]) 
raw.load_data()

print(raw.info)

# %%

# removing projectors so raw data can be inspected for artifacts
ssp_projectors = raw.info["projs"]
raw.del_proj()

# %%
# visualizing raw data with power spectrum and raw data

fig = raw.compute_psd(tmax=np.inf, fmax=250).plot(
    average=True, amplitude=False, picks="data", exclude="bads"
)

# add some arrows at 60 Hz and its harmonics:
for ax in fig.axes[1:]:
    freqs = ax.lines[-1].get_xdata()
    psds = ax.lines[-1].get_ydata()
    for freq in (60, 120, 180, 240):
        idx = np.searchsorted(freqs, freq)
        ax.arrow(
            x=freqs[idx],
            y=psds[idx] + 18,
            dx=0,
            dy=-12,
            color="red",
            width=0.1,
            head_width=3,
            length_includes_head=True,
        )
        
 # Notes on power spectrum

 # for gradiometers, 60 Hz power line and associated harmonics are very visible and dominate local spectra
 # for magnetometers the power line noise is very visible but there are many other frequencies that spike similarly that are not associated
       
    
# %%

# visualizing raw data
raw.plot()

# Notes on noise

# One channel is visibly bad as magnitude is much greater than other channels
# Low frequency drift easily seen in magnetometer channels
# power line noise (consistent oscillations in magnetic field) can be observed easily as well
# high frequency spikes on top of slower drift in eeg is seen in some meg channels (both grad and mag channels), though harder to see compared to eeg
# step like jumps seen in most eeg channels appears at same time as spike in most meg channels (though smaller magnitude relative to eeg)
# there is a spike in eeg that does not appear to show on meg channels, at least not visually

# %%

# Visuallizing heartbeat artifacts (ECG)

# using MNE Python function
ecg_epochs = mne.preprocessing.create_ecg_epochs(raw, baseline=(-0.5, -0.2))
ecg_epochs.plot_image(combine="mean")


# visualizing with topographic map across evoked cardiac event
avg_ecg_epochs = ecg_epochs.average().apply_baseline((-0.5, -0.2))
avg_ecg_epochs.plot_topomap(times=np.linspace(-0.05, 0.05, 11))


# %%

# Visuallizing Eye artifacts (EOG)

# using MNE Python function
eog_epochs = mne.preprocessing.create_eog_epochs(raw, baseline=(-0.5, -0.2))
eog_epochs.plot_image(combine="mean")
eog_epochs.average().plot_joint()


# %%

# low frequency filtering for ICA 

filt_raw = raw.copy().filter(l_freq=1.0, h_freq=None)


# %%

# ICA fit

# We assume the sources of noise, mainly occular and cardiac artifacts,
# are strong and frequent enough to dominate first several PCA components

ica = ICA(n_components=15, max_iter="auto")
ica.fit(filt_raw, reject=dict(eeg=200e-6))  # avoid a couple of big artifacts
ica


# %%

explained_var_ratio = ica.get_explained_variance_ratio(filt_raw)
for channel_type, ratio in explained_var_ratio.items():
    print(f"Fraction of {channel_type} variance explained by all components: {ratio}")

explained_var_ratio = ica.get_explained_variance_ratio(
    filt_raw, components=[0], ch_type="eeg"
)
# This time, print as percentage.
ratio_percent = round(100 * explained_var_ratio["eeg"])
print(
    f"Fraction of variance in EEG signal explained by first component: {ratio_percent}%"
)

# %%













