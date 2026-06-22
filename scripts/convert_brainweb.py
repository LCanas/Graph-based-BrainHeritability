import gzip
import numpy as np
import nibabel as nib

# Read the gzipped raw short data
with gzip.open('t1_icbm_normal_1mm_pn3_rf20.raws.gz', 'rb') as f:
    data = np.frombuffer(f.read(), dtype=np.int16)

# Reshape using BrainWeb's exact dimensions: x=181, y=217, z=181
# Note: BrainWeb dimensions are usually stored in Fortran/C ordering variants
img_data = data.reshape((181, 217, 181), order='F')

# Save cleanly as NIfTI
ni_img = nib.Nifti1Image(img_data, affine=np.eye(4))
nib.save(ni_img, 'sub-brainweb_T1w.nii.gz')