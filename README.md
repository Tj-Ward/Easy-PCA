# Easy voxelwise appearance modeling with PCA

Voxelwise PCA appearance modeling from Fripp et al. 2008, saves the model, and can project / clamp / reconstruct
new images with it. Leave-one-out validation is built in.

Registration and the deformation model from that paper are assumed to be done already.

All images (and the mask) must already be in the same voxel space. This is checked with the nifti headers
(dims, voxel size, affine) before anything is loaded. Nothing is resliced.

Processing order for each image: NaN -> 0, smooth, mask, z-score (if --znorm). Only voxels inside the mask go into the PCA.

**Requirements:** numpy, nibabel, pandas, scipy. Optional: memory_profiler (only for --profile).

**Pre-reqs:** 

    1.) Register your images to a template. All must be in the same space! This is tested in MNI152.
    2.) Intensity normalize your data. Use --znorm to z-score each image inside the mask if desired.
    3.) Images must be readable by Nibabel (nifti's are good)
    4.) Calculate required ram for the number of images you will be loading
    5.) Have fun! :)

**Flags:**

    -d / --datapath    Folder of images or a quoted glob. Ex: '/home/user/imgs/suvr*.nii'   (required)
    -o / --outpath     Where to save the model and outputs. Created if needed. Required unless using --apply
    --mask             Mask in the same voxel space as the images. Optional
    --maskthresh       Mask voxels above this value are kept. Default 0, use ~0.5 for probabilistic masks
    --smooth X Y Z     Smoothing FWHM in mm (SPM12 spm_smooth port). Default 5 5 5, use 0 0 0 to skip
    --znorm            Z-score each image inside the mask (whole volume if no mask)
    --varcutoff        Keep the fewest PC's that explain this much variance. Default 0.95 (same as Fripp et al.)
    --eigencutoff      Also drop PC's that explain less than this fraction on their own. Default 0 (off)
    --nsd              Clamp PC scores to +/- this many SD's (sqrt eigenvalue). Default 3
    --loo              Also run leave-one-out: rebuild the model without each image and reconstruct it
    --apply MODEL      Project / clamp / reconstruct the images in -d with a saved PCA_model.npz instead of running PCA.
                       The model's mask, smoothing and z-scoring are used. Mask/smoothing/PCA flags are ignored (with a warning)
    --overwrite        Overwrite existing outputs without asking
    --profile          Print line by line memory use (needs memory_profiler). Slows down the code, a theoretical estimate is good enough.

**Output (in -o):**

    1.) mean_img.nii.gz and PC<n>_<fraction of variance>.nii.gz, unit length 3D principal components. PC signs are arbitrary.
    2.) PCA_eigenvalues.csv, PCA_eigenvectors.csv, and PCA_scores.csv (each image projected onto the saved PC's)
    3.) PCA_model.npz (mean, PC's, eigenvalues, mask, voxel space, and preprocessing settings) for --apply
    4.) With --loo, LOO/recon_<image>.nii.gz for each image and LOO/LOO_stats.csv (PC's kept, # clamped, RMSE, r)
    5.) With --apply, recon_<image>.nii.gz for each new image and PCA_apply_scores.csv (scores before and after clamping)

**Usage:**

    python easy_PCA.py -d /home/user/imgs -o /home/user/pca_model --mask brainmask.nii --znorm --loo
    python easy_PCA.py -d /home/user/new_imgs --apply /home/user/pca_model/PCA_model.npz -o /home/user/new_recons

**ICA after PCA (easy_ICA.py):**

Runs the same PCA, then FastICA unmixes the k PC's into independent spatial maps (IC<n>_<fraction of variance>.nii.gz)  

Same flags and preprocessing as above plus --seed.  

Clamping is +/- --nsd SD's of the training loadings. Keep easy_PCA.py in the same folder.

Without clamping, reconstructions match PCA since ICA is a rotation of the same PC's.

    python easy_ICA.py -d /home/user/imgs -o /home/user/ica_model --mask brainmask.nii --znorm --loo
    python easy_ICA.py -d /home/user/new_imgs --apply /home/user/ica_model/ICA_model.npz -o /home/user/new_recons

**Methods citations:**  

Fripp, J. et al. (2008). MR-Less High Dimensional Spatial Normalization of 11C PiB PET Images on a Population of Elderly, Mild Cognitive Impaired and Alzheimer Disease Patients. In: Metaxas, D., Axel, L., Fichtinger, G., Székely, G. (eds) Medical Image Computing and Computer-Assisted Intervention – MICCAI 2008. MICCAI 2008. Lecture Notes in Computer Science, vol 5241. Springer, Berlin, Heidelberg. https://doi.org/10.1007/978-3-540-85988-8_53  

Xu, L. et al. (2009). Source-based morphometry. Hum Brain Mapp. https://doi.org/10.1002/hbm.20540, FastICA: Hyvärinen, A. (1999). https://doi.org/10.1109/72.76172  

Meghan C. Campbell, Joanne Markham, Hubert Flores, Johanna M. Hartlein, Alison M. Goate, Nigel J. Cairns, Tom O. Videen, Joel S. Perlmutter
Neurology Aug 2013, 81 (6) 520-527; DOI: 10.1212/WNL.0b013e31829e6f94  


Coded by Tyler J. Ward, implementation of Fripp, J. et al. (2008)    
 *Jagust Lab, U.C. Berkeley*  
 *Memory Lab, Stanford University*  
