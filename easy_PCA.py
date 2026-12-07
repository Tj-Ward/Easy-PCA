#!/usr/bin/env python3

descript_text = r'''
######################################################################################################################################
#   _    _  _____   ____            _        _
#  | |  | |/ ____| |  _ \          | |      | |
#  | |  | | |      | |_) | ___ _ __| | _____| | ___ _   _
#  | |  | | |      |  _ < / _ \ '__| |/ / _ \ |/ _ \ | | |
#  | |__| | |____  | |_) |  __/ |  |   <  __/ |  __/ |_| |
#   \____/ \_____| |____/ \___|_|  |_|\_\___|_|\___|\__, |
#                                      @ Jagust Lab  __/ |
#                                                   |___/
#  Hello and welcome to easy PCA!
#
#  Voxelwise PCA appearance modeling from Fripp et al. 2008, saves the model, and can project / clamp / reconstruct
#  new images with it. Leave-one-out validation is built in. 
#
#  Registration and the deformation model from that paper are assumed to be done already.
#
#  All images (and the mask) must already be in the same voxel space. This is checked with the nifti headers
#  (dims, voxel size, affine) before anything is loaded. Nothing is resliced.
#
#  Processing ordr for each image: NaN -> 0, smooth, mask, z-score (if --znorm). Only voxels inside the mask go into the PCA.
#
#  Pre-reqs:
#      1.) Register your images to a template. All must be in the same space! This is tested in MNI152.
#      2.) Intensity normalize your data. Use --znorm to z-score each image inside the mask if desired.
#      3.) Images must be readable by Nibabel (nifti's are good)
#      4.) Calculate required ram for the number of images you will be loading
#      5.) Have fun! :)
#
#  Flags:
#      -d / --datapath    Folder of images or a quoted glob. Ex: '/home/user/imgs/suvr*.nii'   (required)
#      -o / --outpath     Where to save the model and outputs. Created if needed. Required unless using --apply
#      --mask             Mask in the same voxel space as the images. Optional
#      --maskthresh       Mask voxels above this value are kept. Default 0, use ~0.5 for probabilistic masks
#      --smooth X Y Z     Smoothing FWHM in mm (SPM12 spm_smooth port). Default 5 5 5, use 0 0 0 to skip
#      --znorm            Z-score each image inside the mask (whole volume if no mask)
#      --varcutoff        Keep the fewest PC's that explain this much variance. Default 0.95 (same as Fripp et al.)
#      --eigencutoff      Also drop PC's that explain less than this fraction on their own. Default 0 (off)
#      --nsd              Clamp PC scores to +/- this many SD's (sqrt eigenvalue). Default 3
#      --loo              Also run leave-one-out: rebuild the model without each image and reconstruct it
#      --apply MODEL      Project / clamp / reconstruct the images in -d with a saved PCA_model.npz instead of running PCA.
#                         The model's mask, smoothing and z-scoring are used. Mask/smoothing/PCA flags are ignored (with a warning)
#      --overwrite        Overwrite existing outputs without asking
#      --profile          Print line by line memory use (needs memory_profiler). Slows down the code, a theoretical estimate is good enough.
#
#  Output (in -o):
#      1.) mean_img.nii.gz and PC<n>_<fraction of variance>.nii.gz, unit length 3D principal components. PC signs are arbitrary.
#      2.) PCA_eigenvalues.csv, PCA_eigenvectors.csv, and PCA_scores.csv (each image projected onto the saved PC's)
#      3.) PCA_model.npz (mean, PC's, eigenvalues, mask, voxel space, and preprocessing settings) for --apply
#      4.) With --loo, LOO/recon_<image>.nii.gz for each image and LOO/LOO_stats.csv (PC's kept, # clamped, RMSE, r)
#      5.) With --apply, recon_<image>.nii.gz for each new image and PCA_apply_scores.csv (scores before and after clamping)
#
#  Usage:
#      python easy_PCA.py -d /home/user/imgs -o /home/user/pca_model --mask brainmask.nii --znorm --loo
#      python easy_PCA.py -d /home/user/new_imgs --apply /home/user/pca_model/PCA_model.npz -o /home/user/new_recons
#
#  Methods citations:
#      https://doi.org/10.2967%2Fjnumed.118.207811
#      http://dx.doi.org/10.1007/978-3-540-85988-8_53
#
#  To use this for train / test validation, see the paper below.
#     https://doi.org/10.1212/WNL.0b013e31829e6f94
#
#  Coded by Tyler J. Ward, implementation of Fripp, J. et al. (2008)
######################################################################################################################################'''

import argparse
import os
import glob
import re

import numpy as np
import nibabel as nib
import pandas as pd
from scipy.special import erf
from scipy.ndimage import convolve1d

def profile(func):
    def wrapper(*fargs,**kwargs):
        '''
        Input:  arguments for func
        Output: whatever func returns
        '''
        if args.profile:
            from memory_profiler import profile as mem_profile
            return mem_profile(func)(*fargs,**kwargs)
        return func(*fargs,**kwargs)
    return wrapper

SUPPORTED_EXTENSIONS = [
                      '*.nii',
                      '*.nii.gz',
                      ]
OUTPUT_PATTERN = re.compile(r'^(mean_img|PC\d+_[\d.]+|recon_.+)\.nii\.gz$')

def main():
    if args.apply:
        apply_model()
    else:
        Easy_PCA()
    print('Done!')

def img_name(path):
    return re.sub(r'\.nii(\.gz)?$','',os.path.basename(path))

# Smoothing: python port of SPM12 spm_smooth (1st degree B-spline). All credit to the SPM team.
def spm_smoothkern(fwhm,x,dtype,t=1):
    '''
    Input:  fwhm in voxels, x kernel positions in voxels, dtype, t B-spline degree
    Output: 1D kernel values at x
    '''
    eps =  np.finfo(dtype).eps
    s = (fwhm/np.sqrt(8*np.log(2)))**2+eps
    if t==1:
        w1  =  0.5*np.sqrt(np.divide(2,s))
        w2  =  np.divide(-0.5,s)
        w3  =  np.sqrt(s/2/np.pi)
        krn =  0.5*(erf(w1*(x+1))*(x+1) + erf(w1*(x-1))*(x-1) - 2*erf(w1*x   )* x)+w3*(np.exp(w2*(x+1)**2)+ np.exp(w2*(x-1)**2)- 2*np.exp(w2*x**2))
        krn[krn<0] = 0
    else:
        raise Exception()
    return krn

def smooth1(P,s,dtype=np.float32):
    '''
    Input:  P nibabel image, s FWHM in mm [X Y Z], dtype of the output
    Output: smoothed nibabel image
    '''
    # VOX: array of xyz voxel size
    VOX = np.sqrt(np.sum((P.affine[:3, :3]) ** 2, axis=0),dtype=dtype)
    s  = np.divide(s,VOX,dtype=dtype)
    s1 = np.divide(s,np.sqrt(8*np.log(2)),dtype=dtype)

    x  = np.round(6*s1[0])
    x  = np.arange(-x,x+1,1)
    x  = spm_smoothkern(s[0],x,dtype,1);
    x  = x/np.sum(x)

    y  = np.round(6*s1[1])
    y  = np.arange(-y,y+1,1)
    y  = spm_smoothkern(s[1],y,dtype,1)
    y  = y/np.sum(y)

    z  = np.round(6*s1[2])
    z  = np.arange(-z,z+1,1)
    z  = spm_smoothkern(s[2],z,dtype,1)
    z  = z/np.sum(z)

    out = np.copy(P.get_fdata()).astype(dtype)
    for i, k in enumerate((x,y,z)):
        out = convolve1d(out, k, axis=i)
    out_img = nib.Nifti1Image(out, P.affine.copy(), P.header.copy())
    out_img.header.set_data_dtype(dtype)
    return out_img

def var_percent(d):
    d_percent = d/np.nansum(d)
    return d_percent,np.cumsum(d_percent)

def fmt_mm(zooms):
    return 'x'.join(f'{z:g}' for z in zooms)

def most_common_space(paths):
    keys = []
    for path in paths:
        hdr = nib.load(path).header
        keys.append((hdr.get_data_shape()[:3],tuple(np.round(hdr.get_best_affine(),4).ravel())))
    ref_key = max(keys,key=keys.count)
    return nib.load(paths[keys.index(ref_key)])

def check_voxel_space(paths,ref_img):
    ref_shape = ref_img.shape[:3]
    ref_affine = ref_img.affine
    ref_zooms = ref_img.header.get_zooms()[:3]
    bad = []
    for path in paths:
        hdr = nib.load(path).header
        shape = hdr.get_data_shape()
        if shape[:3] != ref_shape or np.prod(shape[3:]) > 1:
            bad.append(f'{path}: dims {shape} vs {ref_shape}')
        elif not np.allclose(hdr.get_zooms()[:3],ref_zooms,atol=1e-4):
            bad.append(f'{path}: voxel size {fmt_mm(hdr.get_zooms()[:3])} vs {fmt_mm(ref_zooms)} mm')
        elif not np.allclose(hdr.get_best_affine(),ref_affine,atol=1e-4):
            bad.append(f'{path}: affine (orientation / origin) differs')
    if bad:
        raise SystemExit('Not in the same voxel space as the reference:\n  '+'\n  '.join(bad))

@profile
def load_data(IMAGES,ref_img=None,brain_mask=None):
    print('\nChecking voxel space...')
    if ref_img is None:
        ref_img = most_common_space(IMAGES)
    vol_shape = ref_img.shape[:3]
    check_voxel_space(IMAGES,ref_img)
    if brain_mask is None and args.mask:
        check_voxel_space([args.mask],ref_img)
    print(f'  All in {vol_shape} at {fmt_mm(nib.affines.voxel_sizes(ref_img.affine))} mm')

    print('\nLoading and preprocessing images...')
    if brain_mask is None and args.mask:
        brain_mask = nib.load(args.mask).get_fdata().reshape(vol_shape) > args.maskthresh
    elif brain_mask is None:
        brain_mask = np.ones(vol_shape,dtype=bool)

    do_smooth = (args.smooth != 0).any()

    X = np.zeros((brain_mask.sum(),len(IMAGES)))
    for i,path in enumerate(IMAGES):
        # Load, smooth, mask in that order.
        print('  '+path)
        img = nib.load(path)
        img = nib.Nifti1Image(np.nan_to_num(img.get_fdata()),affine=img.affine,header=img.header)

        if do_smooth:
            img = smooth1(img,args.smooth,dtype=np.float64)

        img_vec = img.get_fdata().reshape(vol_shape)[brain_mask]
        if args.znorm:
            if img_vec.std() == 0:
                raise SystemExit(f'Can not z-score {path}, it is constant inside the mask.')
            img_vec = (img_vec - img_vec.mean()) / img_vec.std()
        X[:,i] = img_vec
    return X,brain_mask,ref_img

def save_nii(vec,brain_mask,ref_img,filepath):
    vol = np.zeros(brain_mask.shape)
    vol[brain_mask] = vec
    img = nib.Nifti1Image(vol,affine=ref_img.affine,header=ref_img.header)
    img.set_data_dtype(np.float32)
    img.header['cal_min'] = 0
    img.header['cal_max'] = 0
    img.to_filename(filepath)

def fit_pca(X):
    '''
    Input:  X, voxels x images array. Gets centered in place
    Output: meanVec, D centered data, P eigenvectors (N x N), d eigenvalues, n_pcs number of PC's kept,
            U unit length PC's (voxels x n_pcs)
    '''
    N = X.shape[1]
    if np.ptp(X,axis=1).max() == 0:
        raise SystemExit('No variance between the images (they are all identical inside the mask).')
    meanVec = X.mean(axis=1)
    D = X
    D -= meanVec[:,None]
    Dc = (D.T @ D) * (1/(N-1))
    P, d, _ = np.linalg.svd(Dc, full_matrices=False)
    d_percent,cum_percent = var_percent(d)

    n_pcs = int(np.searchsorted(cum_percent,args.varcutoff) + 1)
    if args.eigencutoff > 0:
        n_pcs = min(n_pcs,int((d_percent >= args.eigencutoff).sum()))
    n_pcs = max(1,min(n_pcs,N-1))

    U = D @ P[:,:n_pcs]
    U = U / np.linalg.norm(U,axis=0)
    return meanVec,D,P,d,n_pcs,U

def project(x,meanVec,U):
    return U.T @ (x - meanVec)

def clamp(w,lam,n_sd):
    lim = n_sd*np.sqrt(lam)
    return np.clip(w,-lim,lim)

def reconstruct(w,meanVec,U):
    '''
    Input:  w PC scores, meanVec, U PC's
    Output: x_hat, reconstructed image vector
    '''
    return U @ w + meanVec

def constrain(x,meanVec,U,lam):
    '''
    Input:  x image vector, meanVec, U PC's, lam eigenvalues
    Output: x_hat reconstruction from the clamped scores, w scores, w_clamped clamped scores
    '''
    w = project(x,meanVec,U)
    w_clamped = clamp(w,lam,args.nsd)
    x_hat = reconstruct(w_clamped,meanVec,U)
    return x_hat,w,w_clamped

def recon_stats(x,x_hat):
    '''
    Input:  x image vector, x_hat reconstruction
    Output: rmse, pearson r
    '''
    rmse = np.sqrt(np.mean((x - x_hat)**2))
    r = np.corrcoef(x,x_hat)[0,1]
    return rmse,r

@profile
def run_loo(X,IMAGES,brain_mask,ref_img):
    print('\nRunning leave-one-out...')
    N = len(IMAGES)
    loo_dir = os.path.join(args.outpath,'LOO')
    os.makedirs(loo_dir,exist_ok=True)
    rows = []
    for j in range(N):
        train = np.delete(np.arange(N),j)
        meanVec,D,P,d,n_pcs,U = fit_pca(X[:,train])
        x_hat,w,w_clamped = constrain(X[:,j],meanVec,U,d[:n_pcs])
        rmse,r = recon_stats(X[:,j],x_hat)
        n_clamped = int((w != w_clamped).sum())
        print(f'  {img_name(IMAGES[j])}: {n_pcs} PCs, {n_clamped} clamped, r = {r:0.3f}, RMSE = {rmse:0.4f}')
        output_filepath = os.path.join(loo_dir,'recon_'+img_name(IMAGES[j])+'.nii.gz')
        if ask_to_overwrite(output_filepath) == True:
            save_nii(x_hat,brain_mask,ref_img,output_filepath)
        rows.append([IMAGES[j],n_pcs,n_clamped,rmse,r])
        del D,U
    df = pd.DataFrame(rows,columns=['Image','PCs','Clamped','RMSE','r'])
    print(f"Mean r = {df['r'].mean():0.3f}, mean PC's = {df['PCs'].mean():0.1f}")
    df_outpath = os.path.join(loo_dir,'LOO_stats.csv')
    if ask_to_overwrite(df_outpath) == True:
        df.to_csv(df_outpath,index=False)

@profile
def Easy_PCA():
    IMAGES = get_data(args.datapath,min_images=3 if args.loo else 2)
    X,brain_mask,ref_img = load_data(IMAGES)
    if args.loo:
        run_loo(X,IMAGES,brain_mask,ref_img) # before fit_pca since that centers X in place

    print('\nRunning PCA on all images...')
    meanVec,D,P,d,n_pcs,U = fit_pca(X)
    d_percent,cum_percent = var_percent(d)
    print(f"Keeping {n_pcs} PC's ({cum_percent[n_pcs-1]:0.4f} of variance)")
    output_filepath = os.path.join(args.outpath,'mean_img.nii.gz')
    if ask_to_overwrite(output_filepath) == True:
        save_nii(meanVec,brain_mask,ref_img,output_filepath)

    print("Saving PC's:")
    for i in range(n_pcs):
        output_filepath = os.path.join(args.outpath,f'PC{i+1}_{d_percent[i]:0.4f}.nii.gz')
        print('  '+output_filepath)
        if ask_to_overwrite(output_filepath) == True:
            save_nii(U[:,i],brain_mask,ref_img,output_filepath)

    df = pd.DataFrame()
    df['PC'] = np.arange(1,len(d_percent)+1)
    df['Eigenvalue percent'] = d_percent
    df['Cumulative percent'] = cum_percent
    df['Eigenvalue'] = d
    df['Saved'] = df['PC'] <= n_pcs
    print('Saving eigenvalues...')
    df_outpath = os.path.join(args.outpath,f'PCA_eigenvalues.csv')
    if ask_to_overwrite(df_outpath) == True:
        df.to_csv(df_outpath,index=False)

    print('Saving eigenvectors...')
    df = pd.DataFrame()
    df['Image'] = IMAGES
    for i,vec in enumerate(P.T):
        df[f'Eigenvector ({i+1})'] = vec
    df_outpath = os.path.join(args.outpath,f'PCA_eigenvectors.csv')
    if ask_to_overwrite(df_outpath) == True:
        df.to_csv(df_outpath,index=False)

    print('Saving PC scores...')
    scores = D.T @ U
    df = pd.DataFrame()
    df['Image'] = IMAGES
    for i in range(n_pcs):
        df[f'PC{i+1}'] = scores[:,i]
    df_outpath = os.path.join(args.outpath,f'PCA_scores.csv')
    if ask_to_overwrite(df_outpath) == True:
        df.to_csv(df_outpath,index=False)

    print('Saving model...')
    model_outpath = os.path.join(args.outpath,'PCA_model.npz')
    if ask_to_overwrite(model_outpath) == True:
        np.savez_compressed(model_outpath,mean=meanVec,U=U,lam=d[:n_pcs],mask=brain_mask,affine=ref_img.affine,
                            zooms=ref_img.header.get_zooms()[:3],smooth=args.smooth,znorm=args.znorm,images=np.array(IMAGES))

@profile
def apply_model():
    print('Loading model:',args.apply)
    model = np.load(args.apply)
    meanVec,U,lam,brain_mask = model['mean'],model['U'],model['lam'],model['mask']
    ref_img = nib.Nifti1Image(np.zeros(brain_mask.shape,dtype=np.uint8),affine=model['affine'])
    if 'zooms' in model.files:
        ref_img.header.set_zooms(model['zooms'])
    args.smooth = model['smooth']
    args.znorm = bool(model['znorm'])
    print(f"  Built from {len(model['images'])} images, {U.shape[1]} PC's, smooth = {args.smooth}, znorm = {args.znorm}, clamp = +/- {args.nsd} SD")

    IMAGES = get_data(args.datapath,min_images=1)
    X,_,_ = load_data(IMAGES,ref_img,brain_mask)
    ref_img = nib.load(IMAGES[0])

    print('Saving reconstructions:')
    rows = []
    for j,path in enumerate(IMAGES):
        x_hat,w,w_clamped = constrain(X[:,j],meanVec,U,lam)
        rmse,r = recon_stats(X[:,j],x_hat)
        n_clamped = int((w != w_clamped).sum())
        output_filepath = os.path.join(args.outpath,'recon_'+img_name(path)+'.nii.gz')
        print(f'  {output_filepath} ({n_clamped} clamped, r = {r:0.3f})')
        if ask_to_overwrite(output_filepath) == True:
            save_nii(x_hat,brain_mask,ref_img,output_filepath)
        rows.append([path,n_clamped,rmse,r] + list(w) + list(w_clamped))
    cols = ['Image','Clamped','RMSE','r'] + [f'PC{i+1}' for i in range(U.shape[1])] + [f'PC{i+1} clamped' for i in range(U.shape[1])]
    df = pd.DataFrame(rows,columns=cols)
    df_outpath = os.path.join(args.outpath,'PCA_apply_scores.csv')
    if ask_to_overwrite(df_outpath) == True:
        df.to_csv(df_outpath,index=False)

def ask_to_overwrite(filepath):
    '''
    if not os.path.exists(filepath) or args.overwrite:
        return True
    get_input = input
    overwrite = get_input('[WARNING] %s already exists - overwrite? '
                          '[y/n]' % (filepath))
    while overwrite not in ['y', 'n']:
        overwrite = get_input('Enter "y" (overwrite) or "n" (cancel).')
    if overwrite == 'n':
        return False
    return True


def get_data(datapath,min_images=2):
    '''
    Input:  datapath, folder or glob. min_images, exits if fewer are found
    Output: sorted list of image paths 
    '''
    print('Searching directory:',datapath)
    images = []
    if os.path.isdir(datapath):
        for extension in SUPPORTED_EXTENSIONS:
            images.extend(glob.glob(os.path.join(datapath,extension)))
    else:
        images = [img for img in glob.glob(datapath) if img.endswith(tuple(ext.lstrip('*') for ext in SUPPORTED_EXTENSIONS))]
    skip = [os.path.abspath(p) for p in [args.mask] if p]
    outputs = [img for img in images if OUTPUT_PATTERN.match(os.path.basename(img)) or os.path.abspath(img) in skip]
    images = sorted(img for img in images if img not in outputs)
    if outputs:
        print(f'  Skipping {len(outputs)} file(s) that look like outputs or the mask')
    print(f'Found {len(images)} images.')
    if len(images) < min_images:
        raise SystemExit(f'Need at least {min_images} image(s).')
    return images

if __name__ == '__main__':
    # Argument parser
    parser = argparse.ArgumentParser(description=descript_text,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-d", "--datapath",type=str, help="Directory where the images are located, or a quoted glob. Ex: '/home/user/imgs/suvr*.nii'", required=True)
    parser.add_argument("-o", "--outpath",type=str, help="Where to save the model and PC's. Required unless using --apply (then default is the image folder).",default='', required=False)
    parser.add_argument("--varcutoff",type=float, help="Keep the fewest PC's that explain this much variance (0-1). Default is 0.95",default=0.95, required=False)
    parser.add_argument("--eigencutoff",type=float, help="Optional: also drop PC's that explain less than this percent 0-1 on their own",default=0, required=False)
    parser.add_argument("--mask",type=str, help="Mask PET images by this... mask. Optional.",default='', required=False)
    parser.add_argument("--maskthresh",type=float, help="Voxels in the mask above this value are kept. Default is 0. Use ~0.5 for probabilistic masks.",default=0, required=False)
    parser.add_argument("--smooth",nargs=3,type=float, help="Smooth images by FWHM in mm (SPM12 spm_smooth port) [X Y Z]. Default is '5 5 5'. Use '0 0 0' to skip.",default=[5, 5, 5] ,required=False)
    parser.add_argument("--znorm",action='store_true', help="Z-score each image inside the mask (zero mean, unit variance) before PCA")
    parser.add_argument("--nsd",type=float, help="Clamp PC scores to +/- this many SD's (sqrt eigenvalue). Default is 3",default=3, required=False)
    parser.add_argument("--loo",action='store_true', help="Also run leave-one-out: rebuild the model without each image and reconstruct it")
    parser.add_argument("--apply",type=str, help="Path to a PCA_model.npz. Project / clamp / reconstruct the images in --datapath instead of running PCA.",default='', required=False)
    parser.add_argument("--overwrite",action='store_true', help="Overwrite existing outputs without asking")
    parser.add_argument("--profile",action='store_true', help="Print line by line memory use (needs memory_profiler). Slow.")

    args = parser.parse_args()
    if args.outpath == '' and not args.apply:
        parser.error('-o/--outpath is required to save the model')
    if not 0 < args.varcutoff <= 1:
        parser.error('--varcutoff must be between 0 and 1')
    if args.nsd <= 0:
        parser.error('--nsd must be greater than 0')
    if not 0 <= args.eigencutoff < 1:
        parser.error('--eigencutoff must be between 0 and 1')
    if args.profile:
        try:
            import memory_profiler
        except ImportError:
            parser.error('--profile needs memory_profiler (pip install memory_profiler)')
    if args.apply:
        ignored = [name for name in ['mask','maskthresh','smooth','znorm','varcutoff','eigencutoff','loo'] if getattr(args,name) != parser.get_default(name)]
        if ignored:
            print('[WARNING] Ignored with --apply (settings come from the model): '+', '.join('--'+name for name in ignored))
    if args.outpath:
        os.makedirs(args.outpath,exist_ok=True)
    else:
        if os.path.isdir(args.datapath):
            args.outpath = args.datapath
        else:
            args.outpath = os.path.dirname(args.datapath)
    args.smooth = np.asarray(args.smooth)

    print(descript_text)
    main()
