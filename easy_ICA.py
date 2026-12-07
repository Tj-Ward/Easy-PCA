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
#  Hello and welcome to easy ICA!
#
#  Spatial ICA after PCA. The PC's kept by easy_PCA.py get unmixed by FastICA into independent spatial maps
#  (source based morphometry, Xu et al. 2009). Saves the model, and can project / clamp / reconstruct new images with it.
#  Leave-one-out validation is built in.
#
#  easy_PCA.py must be in the same folder. Loading, voxel space checks and preprocessing all come from it.
#  Without clamping the reconstructions are the same as easy_PCA.py, ICA is a rotation of the same PC's.
#
#  Flags: same as easy_PCA.py, plus
#      --seed             Seed for FastICA. Default 0. IC's can change a little with the seed
#      --nsd              Clamp IC loadings to +/- this many SD's of the training loadings. Default 3
#
#  Output (in -o):
#      1.) mean_img.nii.gz and IC<n>_<fraction of variance>.nii.gz, unit variance spatial maps. Signs flipped so the long tail is positive.
#      2.) ICA_components.csv (variance and loading SD per IC) and ICA_loadings.csv (each image's loading on each IC)
#      3.) ICA_model.npz (mean, IC maps, loading SD's, mask, voxel space, and preprocessing settings) for --apply
#      4.) With --loo, LOO/recon_<image>.nii.gz for each image and LOO/LOO_stats.csv (IC's kept, # clamped, RMSE, r)
#      5.) With --apply, recon_<image>.nii.gz for each new image and ICA_apply_loadings.csv (loadings before and after clamping)
#
#  Usage:
#      python easy_ICA.py -d /home/user/imgs -o /home/user/ica_model --mask brainmask.nii --znorm --loo
#      python easy_ICA.py -d /home/user/new_imgs --apply /home/user/ica_model/ICA_model.npz -o /home/user/new_recons
#
#  Methods citations:
#      https://doi.org/10.1002/hbm.20540
#      https://doi.org/10.1109/72.761722
#
#  Coded by Tyler J. Ward
######################################################################################################################################'''

import argparse
import os

import numpy as np
import nibabel as nib
import pandas as pd

import easy_PCA as pca

def main():
    if args.apply:
        apply_model()
    else:
        Easy_ICA()
    print('Done!')

def fit_ica(X):
    '''
    Input:  X, voxels x images array. Gets centered in place
    Output: meanVec, M IC maps (voxels x n_ics), M_pinv, A loadings (images x n_ics), ev fraction of variance per IC,
            d eigenvalues, n_ics
    '''
    meanVec,D,P,d,n_ics,U = pca.fit_pca(X)

    # whiten PC maps over voxels
    Uc = U - U.mean(axis=0)
    e,E = np.linalg.eigh(Uc.T @ Uc / len(Uc))
    if e.min() <= 1e-10*e.max():
        raise SystemExit("Can not whiten the PC's (one is flat inside the mask), try a lower --varcutoff.")
    C_isqrt = E @ np.diag(1/np.sqrt(e)) @ E.T
    Z = Uc @ C_isqrt

    # FastICA, symmetric, logcosh
    W = np.random.default_rng(args.seed).standard_normal((n_ics,n_ics))
    for it in range(1000):
        s,u = np.linalg.eigh(W @ W.T)
        W = u @ np.diag(1/np.sqrt(s)) @ u.T @ W
        if it and np.abs(np.abs(np.sum(W*W_old,axis=1)) - 1).max() < 1e-6:
            break
        W_old = W
        G = np.tanh(Z @ W.T)
        W = G.T @ Z / len(Z) - (1 - G**2).mean(axis=0)[:,None]*W
    else:
        print('[WARNING] FastICA did not converge')
    W *= np.sign(np.sum((Z @ W.T)**3,axis=0))[:,None] # long tail positive

    # back to un-whitened, M = sources + constant so M @ loadings + mean rebuilds the PCA recon
    M = U @ C_isqrt @ W.T
    M_pinv = np.linalg.pinv(M)
    A = (M_pinv @ D).T
    ev = (M**2).sum(axis=0) * A.var(axis=0,ddof=1) / d.sum()
    order = np.argsort(ev)[::-1]
    return meanVec,M[:,order],M_pinv[order],A[:,order],ev[order],d,n_ics

def constrain(x,meanVec,M,M_pinv,sd):
    '''
    Input:  x image vector, meanVec, M IC maps, M_pinv, sd loading SD's
    Output: x_hat reconstruction from the clamped loadings, a loadings, a_clamped clamped loadings
    '''
    a = M_pinv @ (x - meanVec)
    a_clamped = np.clip(a,-args.nsd*sd,args.nsd*sd)
    return M @ a_clamped + meanVec,a,a_clamped

@pca.profile
def run_loo(X,IMAGES,brain_mask,ref_img):
    print('\nRunning leave-one-out...')
    loo_dir = os.path.join(args.outpath,'LOO')
    os.makedirs(loo_dir,exist_ok=True)
    rows = []
    for j in range(len(IMAGES)):
        meanVec,M,M_pinv,A,_,_,n_ics = fit_ica(np.delete(X,j,axis=1))
        x_hat,a,a_clamped = constrain(X[:,j],meanVec,M,M_pinv,A.std(axis=0,ddof=1))
        rmse,r = pca.recon_stats(X[:,j],x_hat)
        n_clamped = int((a != a_clamped).sum())
        print(f'  {pca.img_name(IMAGES[j])}: {n_ics} ICs, {n_clamped} clamped, r = {r:0.3f}, RMSE = {rmse:0.4f}')
        output_filepath = os.path.join(loo_dir,'recon_'+pca.img_name(IMAGES[j])+'.nii.gz')
        if pca.ask_to_overwrite(output_filepath) == True:
            pca.save_nii(x_hat,brain_mask,ref_img,output_filepath)
        rows.append([IMAGES[j],n_ics,n_clamped,rmse,r])
    df = pd.DataFrame(rows,columns=['Image','ICs','Clamped','RMSE','r'])
    print(f"Mean r = {df['r'].mean():0.3f}, mean IC's = {df['ICs'].mean():0.1f}")
    df_outpath = os.path.join(loo_dir,'LOO_stats.csv')
    if pca.ask_to_overwrite(df_outpath) == True:
        df.to_csv(df_outpath,index=False)

@pca.profile
def Easy_ICA():
    IMAGES = pca.get_data(args.datapath,min_images=3 if args.loo else 2)
    X,brain_mask,ref_img = pca.load_data(IMAGES)
    if args.loo:
        run_loo(X,IMAGES,brain_mask,ref_img) # before fit_ica since that centers X in place

    print('\nRunning PCA + ICA on all images...')
    meanVec,M,M_pinv,A,ev,d,n_ics = fit_ica(X)
    print(f"Keeping {n_ics} PC's ({d[:n_ics].sum()/d.sum():0.4f} of variance), unmixed into {n_ics} IC's")
    output_filepath = os.path.join(args.outpath,'mean_img.nii.gz')
    if pca.ask_to_overwrite(output_filepath) == True:
        pca.save_nii(meanVec,brain_mask,ref_img,output_filepath)

    print("Saving IC's:")
    for i in range(n_ics):
        output_filepath = os.path.join(args.outpath,f'IC{i+1}_{ev[i]:0.4f}.nii.gz')
        print('  '+output_filepath)
        if pca.ask_to_overwrite(output_filepath) == True:
            pca.save_nii(M[:,i],brain_mask,ref_img,output_filepath)

    print('Saving IC variance and loadings...')
    ics = [f'IC{i+1}' for i in range(n_ics)]
    sd = A.std(axis=0,ddof=1)
    df_loadings = pd.DataFrame(A,columns=ics)
    df_loadings.insert(0,'Image',IMAGES)
    for name,df in [('ICA_components.csv',pd.DataFrame({'IC':ics,'Variance percent':ev,'Loading SD':sd})),('ICA_loadings.csv',df_loadings)]:
        df_outpath = os.path.join(args.outpath,name)
        if pca.ask_to_overwrite(df_outpath) == True:
            df.to_csv(df_outpath,index=False)

    print('Saving model...')
    model_outpath = os.path.join(args.outpath,'ICA_model.npz')
    if pca.ask_to_overwrite(model_outpath) == True:
        np.savez_compressed(model_outpath,mean=meanVec,M=M,sd=sd,mask=brain_mask,affine=ref_img.affine,zooms=ref_img.header.get_zooms()[:3],
                            smooth=args.smooth,znorm=args.znorm,seed=args.seed,images=np.array(IMAGES))

@pca.profile
def apply_model():
    print('Loading model:',args.apply)
    model = np.load(args.apply)
    if 'M' not in model.files:
        raise SystemExit(f'{args.apply} is not an ICA model. Use easy_PCA.py --apply for PCA models.')
    meanVec,M,sd,brain_mask = model['mean'],model['M'],model['sd'],model['mask']
    M_pinv = np.linalg.pinv(M)
    ref_img = nib.Nifti1Image(np.zeros(brain_mask.shape,dtype=np.uint8),affine=model['affine'])
    ref_img.header.set_zooms(model['zooms'])
    args.smooth = model['smooth']
    args.znorm = bool(model['znorm'])
    print(f"  Built from {len(model['images'])} images, {M.shape[1]} IC's, smooth = {args.smooth}, znorm = {args.znorm}, clamp = +/- {args.nsd} SD")

    IMAGES = pca.get_data(args.datapath,min_images=1)
    X,_,_ = pca.load_data(IMAGES,ref_img,brain_mask)
    ref_img = nib.load(IMAGES[0])

    print('Saving reconstructions:')
    rows = []
    for j,path in enumerate(IMAGES):
        x_hat,a,a_clamped = constrain(X[:,j],meanVec,M,M_pinv,sd)
        rmse,r = pca.recon_stats(X[:,j],x_hat)
        n_clamped = int((a != a_clamped).sum())
        output_filepath = os.path.join(args.outpath,'recon_'+pca.img_name(path)+'.nii.gz')
        print(f'  {output_filepath} ({n_clamped} clamped, r = {r:0.3f})')
        if pca.ask_to_overwrite(output_filepath) == True:
            pca.save_nii(x_hat,brain_mask,ref_img,output_filepath)
        rows.append([path,n_clamped,rmse,r] + list(a) + list(a_clamped))
    cols = ['Image','Clamped','RMSE','r'] + [f'IC{i+1}' for i in range(M.shape[1])] + [f'IC{i+1} clamped' for i in range(M.shape[1])]
    df = pd.DataFrame(rows,columns=cols)
    df_outpath = os.path.join(args.outpath,'ICA_apply_loadings.csv')
    if pca.ask_to_overwrite(df_outpath) == True:
        df.to_csv(df_outpath,index=False)

if __name__ == '__main__':
    # Argument parser
    parser = argparse.ArgumentParser(description=descript_text,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-d", "--datapath",type=str, help="Directory where the images are located, or a quoted glob. Ex: '/home/user/imgs/suvr*.nii'", required=True)
    parser.add_argument("-o", "--outpath",type=str, help="Where to save the model and IC's. Required unless using --apply (then default is the image folder).",default='', required=False)
    parser.add_argument("--varcutoff",type=float, help="Keep the fewest PC's that explain this much variance (0-1), that many IC's are made. Default is 0.95",default=0.95, required=False)
    parser.add_argument("--eigencutoff",type=float, help="Optional: also drop PC's that explain less than this percent 0-1 on their own",default=0, required=False)
    parser.add_argument("--mask",type=str, help="Mask PET images by this... mask. Optional.",default='', required=False)
    parser.add_argument("--maskthresh",type=float, help="Voxels in the mask above this value are kept. Default is 0. Use ~0.5 for probabilistic masks.",default=0, required=False)
    parser.add_argument("--smooth",nargs=3,type=float, help="Smooth images by FWHM in mm (SPM12 spm_smooth port) [X Y Z]. Default is '5 5 5'. Use '0 0 0' to skip.",default=[5, 5, 5] ,required=False)
    parser.add_argument("--znorm",action='store_true', help="Z-score each image inside the mask (zero mean, unit variance) before PCA")
    parser.add_argument("--nsd",type=float, help="Clamp IC loadings to +/- this many SD's of the training loadings. Default is 3",default=3, required=False)
    parser.add_argument("--seed",type=int, help="Seed for FastICA. Default is 0",default=0, required=False)
    parser.add_argument("--loo",action='store_true', help="Also run leave-one-out: rebuild the model without each image and reconstruct it")
    parser.add_argument("--apply",type=str, help="Path to an ICA_model.npz. Project / clamp / reconstruct the images in --datapath instead of running ICA.",default='', required=False)
    parser.add_argument("--overwrite",action='store_true', help="Overwrite existing outputs without asking")
    parser.add_argument("--profile",action='store_true', help="Print line by line memory use (needs memory_profiler). Slow.")

    args = parser.parse_args()
    pca.args = args # easy_PCA functions read args from their own module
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
        ignored = [name for name in ['mask','maskthresh','smooth','znorm','varcutoff','eigencutoff','seed','loo'] if getattr(args,name) != parser.get_default(name)]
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
