#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Oct 23 13:44:50 2026

@author: crito25
"""
import os 
import pandas as pd
import matplotlib.pyplot as plt
import mne
import mne_nirs
from nilearn.plotting import plot_design_matrix

abspath = os.path.abspath(__file__)
dname = os.path.dirname(abspath)
os.chdir(dname)

def individual_analysis(preprocessed_haemo, plot_design=False):

    # Cut out just the short channels for creating a GLM repressor
    #short_chans = mne_nirs.channels.get_short_channels(preprocessed_haemo)
    long_chans = mne_nirs.channels.get_long_channels(preprocessed_haemo)

    # Create a design matrix
    design_matrix = mne_nirs.experimental_design.make_first_level_design_matrix(
        long_chans,
        drift_model="cosine",
        high_pass=0.005,  # Must be specified per experiment
        hrf_model="spm",
        stim_dur=5.0, # Must be specified per experiment 
    )

    # Append short channels to design matrix
    #design_matrix["ShortHbO"] = np.mean(short_chans.copy().pick(picks="hbo").get_data(), axis=0)
    #design_matrix["ShortHbR"] = np.mean(short_chans.copy().pick(picks="hbr").get_data(), axis=0)

    # Run GLM
    print("Solving GLM..")
    glm_est = mne_nirs.statistics.run_glm(preprocessed_haemo, design_matrix, 
                                          noise_model="auto")

    if plot_design:
        fig, ax1 = plt.subplots(figsize=(10, 6), constrained_layout=True)
        fig = plot_design_matrix(design_matrix, ax=ax1)
        plt.savefig(f'results_glm/subject_{subject}/design_matrix.png')
        plt.show()

    return glm_est, design_matrix
# Prepare folder for processed data
glm_folder = "glm_data" #move to next script
if not os.path.isdir(glm_folder):
    os.mkdir(glm_folder)
subjects =   ['01', '02', '03', '04', '05']
tasks = ['covert', 'overt']
cha_frames = []
for subject in subjects:
    for task in tasks:
        # Run the GLM analysis
        snirf_path = f"preprocessed_data/subject_{subject}/preprocessed_{task}.snirf"
        preprocessed_data = mne.io.read_raw_snirf(snirf_path)
        glm_fname = f"{glm_folder}/{subject}_glm.h5"
        glm_est, design_matrix = individual_analysis(preprocessed_data, plot_design=False)
        
        # You can save GLM results in HDF5 form like this if you want
        #glm_est.save(glm_fname, overwrite=True)
    
        # Append results per channel and ROI to larger dataframe for later export
        cha = glm_est.to_dataframe()
        cha['subject'] = subject
        #cha['task'] = task #not needed
        cha_frames.append(cha)

cha_data = pd.concat(cha_frames, ignore_index=True)
cha_data.to_csv("glm_data/cha_data.csv")
print('done')