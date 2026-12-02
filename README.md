# Winnie

Python package focusing on PSF-subtraction and forward modeling of circumstellar disks in high-contrast imaging data using reference star differential imaging (RDI). This initial release focuses on JWST coronagraphic observations and supports 1) RDI PSF-subtraction in various flavors, 2) disk model convolution using synthetic PSF grids, and 3) forward modeling for RDI.

RDI PSF subtraction and forward modeling should work for any JWST coronagraphy.
However, model convolution is only directly supported for JWST round mask and
MIRI 4QPM data
(for now) — so, excludes NIRCam bar mask data. For forward
modeling of these data, you will need to provide one of a) your own PSF grid,
b) PSF grid generation functions, or c) already-convolved models. See
documentation for winnie.SpaceRDI.prepare_convolution and
winnie.SpaceRDI.set_circumstellar_model for more information.

Open an issue if you have any problems or want to suggest new features.

## Installation

#### Clone this repository:

```
git clone https://github.com/kdlawson/Winnie.git
```

#### (Optional) Create a conda environment for Winnie and its dependencies, then activate it:

Note: if you already have SpaceKLIP installed, you can install Winnie in that environment instead to save some trouble. In this case, consider adding the --dry-run keyword after "pip install" in the commands below to be sure that the changes that pip will make are acceptable to you. If they are, rerun the command without --dry-run. If they are not, create a new environment and proceed.

```
conda create -n winnie python=3.11
conda activate winnie
```

#### If it isn't already installed, install SpaceKLIP:

E.g., 

```
pip install git+https://github.com/spacetelescope/spaceKLIP.git
```

Or follow instructions in the [SpaceKLIP
documentation](https://spaceklip.readthedocs.io/en/latest/Installation-and-dependencies.html).


#### Change directory to the cloned repository:

```
cd Winnie
```

#### Install Winnie and its dependencies:

Installation with optional dependencies needed to run the tutorials:

```
pip install ".[tutorials]"
```

Minimal installation:

```
pip install .
```

#### Install data files for dependencies:

Before using Winnie, you'll need to install data files and set up environment variables required by a number of dependencies. Instructions for this are provided at the bottom of the [SpaceKLIP installation instructions](https://spaceklip.readthedocs.io/en/latest/Installation-and-dependencies.html).

## Usage

### Input data:

The code assumes your data were processed through the imagetools shift_frames
step from SpaceKLIP (align_frames in older versions), such that the position of the star is the same in all
images. I'd also strongly recommend coadding your integrations for each
exposure before proceeding. The code will do this anyway, but is much less
careful about updating header info. For a SpaceKLIP imagetools object called
ImageTools, this is just:

> ImageTools.coadd_frames()

For NIRCam coronagraphy, I would also suggest running SpaceKLIP's
NIRCam background subtraction routine as a final step:

> ImageTools.subtract_nircam_coron_background()

### Example:

```
from winnie import SpaceRDI
from spaceKLIP import database
import astropy.units as u
import glob

db = database.Database(output_dir='./psfsub/')  # Initialize the SpaceKLIP database

db.read_jwst_s012_data(datapaths=sorted(glob.glob('./coadded/*calints.fits')))  # Load calints from local dir 'coadded'

wdb = SpaceRDI(db,                    # Initialize the SpaceRDI object from the spaceKLIP database
               overwrite=True,        # Overwrite any existing SpaceRDI outputs
               r_opt=[0,4]*u.arcsec)  # Optimize the RDI PSF model over the region 0-4 arcsec from the star

wdb.load_concat('JWST_NIRCAM_NRCALONG_F356W_MASKRND_MASK335R_SUB320A335R')  # Load data for the desired concatenation

reduc = wdb.run_rdi(save_products=True)  # Carry out a basic RDI reduction and save products to output_dir
```

### Tutorials:

Included in the tutorials directory (for use with the [tutorial notebooks](https://github.com/kdlawson/Winnie/tree/main/tutorials):

- NIRCam observations of AU Mic and reference stars (GTO 1184; PI Josh
  Schlieder). Analysis of these data is reported in Lawson et al. (2023). These
  data are featued in tutorials 1-6.

- MIRI/4QPM observations of HD 106906 from GTO 1277 (PI: Pierre-Olivier Lagage)
  with reference observations from GTO 1194 (PI: Chas Beichman). Analysis of
  these data is reported in Rouan et al. (2025). These
  data are featued in tutorial 7.


### Hardware acceleration:

Winnie's most computationally intensive calculations (PSF subtraction, model convolution,
deconvolution, and the interpolation involved in rotating and distortion correcting images) are
carried out with [PyTorch](https://pytorch.org), so they can run on an Apple Silicon GPU
(`'mps'`), a CUDA GPU (`'cuda'`), or the CPU (`'cpu'`). By default, the best available of these
is used, with priority `'mps'` > `'cuda'` > `'cpu'`. To choose a different device:

```
import winnie

winnie.set_default_device('cpu')               # for everything in this session, or
wdb = winnie.SpaceRDI(db, device='cuda:1')     # for a particular SpaceRDI (and its convolver)
```

The default can also be set by defining the `WINNIE_DEVICE` environment variable before importing
Winnie (e.g., `WINNIE_DEVICE=cpu`). Notes:

- Apple's `'mps'` backend does not support float64, so calculations on it are carried out in
  float32 (on the CPU and CUDA, float64 inputs are processed in float64). In tests, results from
  `'mps'` and `'cpu'` differ by well below the noise level of the data.
- Winnie sets `PYTORCH_ENABLE_MPS_FALLBACK=1` before importing PyTorch so that any operations that
  are not implemented for `'mps'` run on the CPU instead of raising an error. This only works if
  Winnie is imported before PyTorch; set the variable to `0` (before starting Python) to opt out.
- The `ncores` argument of `SpaceRDI`, if positive, sets the number of CPU threads PyTorch uses for
  calculations on the CPU (`torch.set_num_threads`), which is also the number of threads used to
  convolve images with spatially varying PSFs in parallel.
- Rotation, derotation, and distortion correction use PyTorch's bicubic interpolation, which is not
  identical to the cubic spline interpolation that was used previously.

### Current limitations:

- The pixel coordinates used for distortion correction come from pySIAF, which runs on the CPU. They are cached
  (up to 128 MiB by default; see `winnie.distortion.set_coordinate_cache_size`), so they are only calculated the first
  time a particular geometry is encountered (e.g., when forward modeling, or when reducing the same data repeatedly), but
  that first calculation is not accelerated.

- winnie.SpaceRDI should propagate pixel-wise uncertainties from the ERR FITS extensions by default. However, a) these neglect speckle noise / speckle residuals, and b) the current SpaceKLIP ramp fitting with pseudo reference pixels significantly reduces noise but doesn't change the noise maps versus the standard pipeline — so these (generally) overestimate the noise. In other words, these are not statistically robust currently, but may still be useful for relative comparisons.

- Explicit support for other observatories / observing modes is not yet included. However, most of the underlying functions are generalized for use with other data (e.g., winnie.rdi.rdi_residuals). They simply lack the automated loading / book-keeping / etc. provided for JWST coronagraphy. Please reach out if you would like guidance in using these tools with other data.

## Citation

There is no dedicated reference for Winnie yet. However, the majority of the methods used by Winnie have been published. Some suggested citations for specific procedures implemented in the code are provided below.

For use of the Model Constrained RDI (MCRDI), please cite:
[Lawson et al. (2022)](https://ui.adsabs.harvard.edu/abs/2022ApJ...935L..25L/abstract)

For the JWST convolution procedure, please cite:
[Lawson et al. (2023)](https://ui.adsabs.harvard.edu/abs/2023AJ....166..150L/abstract)

Please also consider including citations to Winnie's dependencies — especially those that are under active development. Whether you're directly importing these packages or not, they are critical building blocks for the existence of this tool. I can assure you that there is no world in which I started working on this, noticed that POPPY didn't exist, and said to myself "Oh, I guess I'll just have to write some code to simulate optical propagation for telescopes". This package simply wouldn't exist and you wouldn't be using it for your science. For the continued existence of this package, these actively-developed dependencies require funding, and the would-be funding sources require evidence that these dependencies are being used. <font color='red'>**Let funding sources know that you have an interest in the continued development of these dependencies by citing them in your publications that make use of Winnie.**</font>

Among these dependencies are:  

    Astropy (Astropy Collaboration et al. 2013, 2018, 2022)  
    JWST Calibration Pipeline (Bushouse et al. 2022)
    LMFIT (Newville et al. 2022)  
    Matplotlib (Hunter 2007; Caswell et al. 2021)  
    NumPy (Harris et al. 2020)  
    POPPY (Perrin et al. 2012)  
    pyKLIP (Wang et al. 2015)  
    PyTorch (Paszke et al. 2019)  
    SciPy (Virtanen et al. 2020)  
    SpaceKLIP (Kammerer et al. 2022)  
    Vortex Image Processing (Gomez Gonzalez et al. 2017)  
    WebbPSF (Perrin et al. 2014)  
    WebbPSF-ext (Leisenring 2021)  

For publications drafted with aastex, these can simply be included in the acknowledgments using the \software tag:
> \software{Astropy \citep{astropy2013, astropy2018, astropy2022},...}  

Finally: the namesake of this package is a small dog named Winnie. Much of this code was written during COVID-19 lockdowns and the aftermath with Winnie sitting on my lap (indeed, I often worked hours later than I intended because she was asleep, and what sort of monster would wake a sleeping puppy?). If companionship was regarded as a criterion for authorship, Winnie would be the first author on the publication for this software. Feel free to include an acknowledgement of Winnie's contributions to this tool instead of or in addition to citing my silly little papers. E.g.,  
> We acknowledge a humble dog named Winnie, whose companionship contributed significantly to the creation of the software called \texttt{Winnie}, which is utilized herein.

<figure>
<img src="winnie.jpeg" alt="A picture of a small black dog with white markings looking upwards while wearing a frog hoodie and standing in front of the JWST image of the Carina Nebula" width="500"/>
<figcaption>Fig.1 - a small dog named Winnie visiting the Carina Nebula.</figcaption>
</figure>