Automatic SEM Image Segmentation
================================
The files and images in this repository accompany the following publication:

[B. Ruehle, J. F. Krumrey, V.-D. Hodoroaba, Scientific Reports, _Workflow towards Automated Segmentation of Agglomerated, Non-Spherical Particles from Electron Microscopy Images using Artificial Neural Networks_, **2020**, DOI: 10.1038/s41598-021-84287-6](https://doi.org/10.1038/s41598-021-84287-6)

If you use the files, data, or code in your own work, please cite the above article.

![Image](./ToC.jpg "ToC")

Folder Structure:
-----------------
  * **Archive:** Contains the files discussed and used in the original [publication](https://doi.org/10.1038/s41598-021-84287-6).
    - **Automatic_SEM_Image_Segmentation:** Contains the version of the Python code that was used in the original publication.
	- **Other Scripts:** Contains scripts for calculating the various metrics discussed in the publication.
	- **Trained Neural Network Models:** Contains the fully trained neural networks for SEM image segmentation trained on simulated and manually annotated masks as well as the fully trained classification network trained on manually annotated classes for the masks, as discussed in the publication.
  * **Datasets:** Contains the datasets used in the publication. The dataset is also available via [Zenodo](https://zenodo.org/record/4563942) (DOI: 10.5281/zenodo.4563942). It has the following subfolders:
    - **Electron Microscopy Image Masks:** Contains the manually annotated segmentation and classification masks for the SEM images.
    - **Electron Microscopy Images:** Contains the raw, unprocessed SEM and TSEM images used in the publication
  * **ImageJ Plugin:** Contains an ImageJ Plugin (beta version) that allows to use the fully trained neural networks in inference mode as well as some basic filters directly from ImageJ
  * **Other Scripts:** Contains example files (python and jupyter notebook) demonstrating how to use the trained models for segmenting and classifying SEM images
  * **Releases:** Contains the different versions of the implementation of the workflow.

How to use:
-----------
  1. To train your own network for fully automated segmentation, download the python scripts of the desired version from the `Releases` folder and place them in a new directory.
  2. Create the following sub directories:
     * `Input_Images`
     * `Input_Masks`
  3. Place the SEM images in the `Input_Images` folder and some exemplary particle outlines (white on a black background, see `Archive/Automatic_SEM_Image_Segmentation/Input_Masks` for examples) in the `Input_Masks` directory.
     
     *Several particle types (version 1.3.0 and later):* If your images show particle types that look very different (e.g., different materials or imaging conditions), put the images and exemplary masks of each type into subfolders with the same name, e.g., `Input_Images/TiO2` and `Input_Masks/TiO2`, `Input_Images/Au` and `Input_Masks/Au`. The WGAN and CycleGAN are then trained separately for every particle type (working directories `1_WGAN/<type>` and `2_CycleGAN/<type>`, generated files are prefixed with the type name), and a single UNet is trained on the fake images of all types and used to segment all images (results in `Output_Masks_UNet/<type>`). The mask simulation settings, `DARK_BACKGROUND`, and `NUM_SIMULATED_MASKS` can be set for individual types in `PARTICLE_TYPE_SETTINGS` in `StartProcess.py`. Images placed directly in `Input_Images` next to the subfolders are treated as an additional type called `default` (with the masks placed directly in `Input_Masks`). Without subfolders, everything works as before.
  4. Install the required packages for the version you downloaded by running
	 ```
	 pip install -r requirements.txt
	 ```
	 The requirements are different for the different releases of the workflow. Please also make sure that your python version, as well as the CUDA and cuDNN versions are compatible with the packages from requirements.txt (especially the tensorflow version)
  5. Open the `StartProcess.py` file and choose the options and parameters you want for training (or skip this step and use the standard options). You probably want to at least set the tile size, and the cycleGAN and UNet batch sizes, though. The tile size should be large enough to fit roughly 100-150 particles (if there are significantly more or less, you might also have to adjust the minimum and maximum number of particles in the simulated masks), and the batch sizes can then usually just be increased until you run out of GPU memory.
  6. Start the process by running `python StartProcess.py`
  
Releases:
-----------------
  * **1.3.0**
	New release (with the help of *Claude Opus 5.5 High*) with several fixes that affect the training dynamics and the quality of the results, some new options, and some breaking changes. Models trained with previous versions are not compatible with this version (UNet), and results will differ from previous versions. For requirements, see requirements.txt in the subfolder. *NB: Tensorflow 2.17.0 has a known issue with setting some library paths correctly. If it does not run on the GPU, consider the fix described [here](https://github.com/tensorflow/tensorflow/issues/113541).*
	- Bugfixes in CycleGAN:
		* Masks were shifted by up to 3 pixels with respect to the particles when running inference on whole images whose height or width is not a multiple of 8 (the padding added in the generator was not removed again).
		* The linear learning rate decay had no effect (only the unused default optimizer was updated, not the 4 optimizers of the generators and discriminators).
		* The image pool had no effect with the tensorflow backend (it is now implemented with tensor operations, so it also works inside compiled functions), and it only returned 2 images per batch with both backends.
		* The generators were trained with different objectives with the tensorflow and pytorch backends. Now both backends behave the same: each generator is only updated with the gradients of its "own" losses (this keeps the image-to-mask generator from hiding image information in the masks). The original behavior (both generators are updated with all losses) can be restored with `full_cycle_gradients = True`.
		* The training images for CycleGAN had inconsistent intensity ranges (augmented image tiles were not contrast-stretched like the other tiles, and 16 bit images overflowed), and the filter for removing background tiles compared intensities on different scales.
		* The images saved after each epoch were generated from modified (rescaled) test images.
	- New options to reduce shifted masks and "hallucinated" particles: noise can be added to the fake masks in the cycle (`cycle_noise_std`), and synthetic image/mask pairs in which a large fraction of the particles lies outside the mask can be discarded (`max_hallucination_fraction` in step 5).
	- UNet: the network now outputs logits, and the losses are computed from the logits (numerically more stable than from probabilities). The decoder now uses the number of filters specified by `UNET_FILTERS` (previously hard-coded to 32, as in the original MultiResUNet implementation). The weight decay can now be set via `weight_decay`.
	- WGAN: the gradient penalty is now calculated at points sampled uniformly between real and fake images (as in the WGAN-GP paper), and `grid_type` is now respected when simulating masks (previously, a hexagonal grid was always used when `max_overlap` was set, so the minimum and maximum number of particles were ignored). Without a grid, the minimum and maximum number of particles now refer to the image tile (previously, the particles were distributed over a much larger padded canvas, so only ~30% of them ended up in the tile), and particles that are discarded because of `max_overlap` are replaced.
	- Several smaller bugfixes (e.g., loading the most recent model, the GPU selection in `StartProcess.py`, loading RGB(A) and 16 bit images, and some measurements in `Measurements.py`), and type annotations for all functions.
	- Multi-GPU training is not supported (`keras.distribution` is only implemented for the JAX backend), a warning is shown instead.
	- Faster mask simulation and post-processing (identical results): `numba` was added to the requirements (it is used automatically by `opensimplex` to generate the Perlin noise, which makes simulating the masks ~25x faster), and the conversion to 4-connectivity (~500x) and the calculation of mean particle intensities (~30x) were vectorized.
	- New feature: several particle types can be processed in one run by putting their images and masks into subfolders of `Input_Images` and `Input_Masks` (see "How to use"). The WGAN and CycleGAN are trained per particle type (with individual mask simulation settings, if desired), and one UNet is trained on all of them.
    - Comparison of performance on the training and test datasets in this repository when run with standard parameters (only one run, (mostly) unseeded random number generators, tested on a 40GB shard of an A100 GPU on Ubuntu 24.04.5 LTS, python 3.12.16, CUDA as supplied by the respective Tensorflow and Torch versions, KMD Version: 615.71.10):
      
      | backend        | Avg IoU (Img) | Avg IoU (Inst - Legacy) | Avg IoU (Inst - New) | Avg F1 (Inst - New) | Avg Youdens Index | run time |
      |----------------|---------------|-------------------------|----------------------|---------------------|-------------------|----------|
      | tensorflow     | 0.8799        | 0.6184                  | 0.8459               | 0.7841              | 0.9250            | 3:17 h   |
      | pytorch        | 0.8749        | 0.6198                  | 0.8478               | 0.7450              | 0.9122            | 5:51 h   |
      | publ. (v1.0.0) | 0.8108        | 0.6544                  | -                    | -                   | 0.8546            | -        |
      
  * **1.2.0**
	All code, models and training loops were ported to Keras v3, so the entire workflow can now be run with tensorflow or pytorch as a backend with minimal changes. To use pytorch instead of tensorflow, just change the second and third lines in `StartProcess.py` to:
	```python
	# os.environ["KERAS_BACKEND"] = "tensorflow"
	os.environ["KERAS_BACKEND"] = "torch"
    ```
 	For requirements, see requirements.txt in the subfolder. Tested on Debian GNU/Linux 11 (bullseye), python 3.10.13, CUDA 12.3, cuDNN 8.9.0, NVIDIA Driver v550.54.14
	- The release also includes some small updates and bugfixes, and some refactoring/consistency changes of the custom training loops for tensorflow and pytorch.
	- CycleGAN uses an image buffer now, as suggested in the original paper and implementation (can be disabled by setting the pool size to 0).
	- Some default parameters have changed.
    - The performance on the training and test datasets in this repository when run with standard parameters seems to be similar across backends (only one run, (mostly) unseeded random number generators):
      
      | backend        | Avg IoU (Img) | Avg IoU (Inst) | Avg Youdens Index | val loss | val acc | val mae | run time |
      |----------------|---------------|----------------|-------------------|----------|---------|---------|----------|
      | tensorflow     | 0.8762        | 0.5750         | 0.9120            | 0.4316   | 0.9858  | 0.2532  | 4:18 h   |
      | pytorch        | 0.8502        | 0.5162         | 0.9008            | 0.3996   | 0.9968  | 0.2190  | 6:35 h   |
      | publ. (v1.0.0) | 0.8108        | 0.6544         | 0.8546            | -        | -       | -       | -        | 
      
      NB: For unknown reasons, the run time was ~50% faster with the tensorflow backend, however, the peak memory consumption was also ~50% higher, meaning you might have to use smaller batch sizes, which will in turn also make the execution time longer again. 
  * **1.1.1**
	Various small updates and bugfixes, and some new features (mainly for working with TEM images). For requirements, see requirements.txt in the subfolder. Tested on Windows 10, python 3.10.6, CUDA 11.2, cuDNN 8.1.0.
	- Features were added for simulating fake masks that can help arranging particles in a way they are often found in TEM images.
	- Option for using dark particles on a bright background was added (as often found in brightfield TEM images).
	- Some default parameters were changed.
	- Several bugfixes:
		* Spawning processes as a workaround for tensorflow not freeing GPU memory now works as intended
		* Fixed a bug with loading models by specifying a path
		* Fixed a bug with the learning rate scheduler for rate decay
  * **1.1.0**
    First major new release with various changes. For requirements, see requirements.txt in the subfolder. Tested on Windows 10, python 3.10.6, CUDA 11.2, cuDNN 8.1.0.
    - The code has been completely refactored and streamlined towards the most used applications.
	- The code now runs with much more recent versions of python and the dependencies.
	- The cycleGAN implementation is now based on code published under the Apache license, so all code components use very permissive licenses now.
	- In general, options from the previous version (e.g., from cycleGAN) were implemented as well in the new version. Some default parameters have changed to parameters that give an equal or better performance in our experience, but they can of course be further tuned or changed back if desired.
	- While still using image tiles for training on a GPU (if available), images are now no longer tiled for inference by default (this is possible due to the fully convolutional nature of UNets). Since full images are typically too large to fit on the GPU, inference is now done on a CPU by default. This is usually slower, but the benefits of avoiding tiling/stitching artifacts probably outweigh the performance constraints. This behavior can be changed in the `StartProcess.py` file.
	- Some redundancies have been removed, e.g., having the exact same image files stored at different locations for training and inference in the different steps.
	- The new version offers some new features and several "Quality of Life" changes, such as:
		* possibility to use dataloaders for loading the images dynamically from the hard drive: useful for very large training sets when CPU memory (not GPU memory) becomes limiting.
		* possibility to add Gaussian noise to discriminator layers in cycleGAN to avoid "overtraining" the discriminator and mode collapse in the generator (which is the default setting now), possibility to add a skip connection between input and output layer in the generators (as done in UNets - here it is conceptually similar to using identity mappings), as well as using an "asymmetric" network with binary crossentropy for the generator producing fake masks and mean absolute error for the generator producing fake microscopy images.
		* new options and improved performance for simulating fake masks after WGAN training.
		* making it easier to work with arbitrarily sized images and masks (will be padded automatically to meet shape requirements imposed by the neural network architecture).
		* being more flexible with the image inputs: the code will try to read different image files (not only tif as is in version 1.0.x), will automatically infer the image shape and reshape/convert if necessary (e.g., the masks no longer have to be 8 bit single channel black and white images with black pixels having a value of 0 and white pixels having a value of 255 - they still have to be black and white, but could also be stored in rgb format or have black pixels as 0 and white pixels as 1, etc.).
		* the readability of the code is improved: the main options are given at the beginning, more advanced options can be found deeper within the code, and the naming and structure of the variables and directories used in the different steps is more consistent now.
		* several other small changes
  * **1.0.1**
    Various small updates, bugfixes, and consistency changes. For requirements, see requirements.txt in the subfolder. Tested on Windows 10, python 3.7.4, CUDA 10.1, cuDNN 7.6.
  * **1.0.0**
    First release of the code, together with the original publication (same version as in the `Archive/Automatic_SEM_Image_Segmentation` folder). For requirements, see requirements.txt in the subfolder. Tested on Windows 10, python 3.7.4, CUDA 10.1, cuDNN 7.6.

Examples:
---------
The following images illustrate a few examples of particles consisting of different materials (Au, TiO2, BaSO4, SiO2, FeOx) and imaged with different techniques (SEM, eSEM, TEM), and their segmentation masks that were obtained automatically using the above algorithm (or slight variations thereof).
![Image](./Examples.gif "Examples")

Licenses:
---------
The files of this project are provided under different licenses, please refer also to the [license file](./LICENSE) in the root directory for details. In short, the following licenses are used:  
  * The scientific publication itself is published under the Creative Commons Attribution 4.0 International license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode), and was first published in [Scientific Reports](https://doi.org/10.1038/s41598-021-84287-6).  
  * The training and validation data and the derived images and masks are published under the Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International license ([CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode)).  
  * The ImageJ Plugin is published under the [MIT license](https://opensource.org/licenses/MIT).  

Parts of the code used in this project are based on code published under the following licenses:
  1. Versions 1.0.x
     * The Python implementation of the workflow is published under the [GNU General Public License v3.0](https://www.gnu.org/licenses/gpl-3.0-standalone.html)
     * The WGAN implementation used in these versions is based on the work by A. K. Nain published on the [Keras website](https://keras.io/examples/generative/wgan_gp/) under the [Apache License v2.0](https://www.apache.org/licenses/LICENSE-2.0.txt).  
     * The cycleGAN implementation used in these versions is based on the work by S. T. Karlson published on [GitHub](https://github.com/simontomaskarlsson/CycleGAN-Keras) under the [GNU General Public License v3.0](https://www.gnu.org/licenses/gpl-3.0-standalone.html).  
     * The MultiRes UNet implementation used in these versions is based on the work by N. Ibtehaz published on [GitHub](https://github.com/nibtehaz/MultiResUNet) under the [MIT license](https://opensource.org/licenses/MIT).  
  2. Versions >= 1.1.0
     * The Python implementation of the workflow is published under the [MIT license](https://opensource.org/licenses/MIT).
     * The WGAN implementation used in these versions is based on the work by A. K. Nain published on the [Keras website](https://keras.io/examples/generative/wgan_gp/) under the [Apache License v2.0](https://www.apache.org/licenses/LICENSE-2.0.txt).  
     * The cycleGAN implementation used in these versions is based on the work by A. K. Nain published on [Keras website](https://keras.io/examples/generative/cyclegan/) under the [Apache License v2.0](https://www.apache.org/licenses/LICENSE-2.0.txt) and J. Y. Zhu et al. published on [GitHub](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) under the [BSD license](https://opensource.org/license/bsd-2-clause).  
     * The MultiRes UNet implementation used in these versions is based on the work by N. Ibtehaz published on [GitHub](https://github.com/nibtehaz/MultiResUNet) under the [MIT license](https://opensource.org/licenses/MIT).
