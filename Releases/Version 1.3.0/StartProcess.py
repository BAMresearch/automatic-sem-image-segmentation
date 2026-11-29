from __future__ import annotations

import os
os.environ["KERAS_BACKEND"] = "tensorflow"                                  # Use tensorflow backend
# os.environ["KERAS_BACKEND"] = "torch"                                     # Use pytorch backend

# Options for training and inference on a GPU (set before tensorflow/pytorch are imported)
USE_GPUS_NO = 0                                                             # Index of the GPU used for training (e.g., 0 for the first GPU, 2 for the third GPU). Multi-GPU training is currently not supported (if a list such as (0, 1) is given, only the first visible GPU is used)
USE_GPU_FOR_WHOLE_IMAGE_INFERENCE = False                                   # If set to False, inference of whole images (as opposed to image tiles) will be done on a CPU (slower, but generally necessary due to GPU memory restrictions). Has no effect if RUN_INFERENCE_ON_WHOLE_IMAGE=False
ALLOW_MEMORY_GROWTH = True                                                  # Whether to pre-allocate all memory at the beginning or allow for memory growth

if not isinstance(USE_GPUS_NO, (list, tuple)):
    USE_GPUS_NO = (USE_GPUS_NO, )
os.environ['CUDA_VISIBLE_DEVICES'] = ','.join((str(i) for i in USE_GPUS_NO))

from datetime import datetime
import multiprocessing as mp

import WassersteinGAN
import CycleGAN
import UNet_Segmentation
import HelperFunctions

# General Setup
ROOT_DIR = os.path.abspath("./")                                            # Root Directory for process
INPUT_DIR_MASKS = os.path.join(ROOT_DIR, 'Input_Masks')                     # Directory with exemplary masks of single particles
INPUT_DIR_IMAGES = os.path.join(ROOT_DIR, 'Input_Images')                   # Directory with the real images that should be segmented
OUTPUT_DIR_CYCLEGAN = os.path.join(ROOT_DIR, 'Output_Masks_CycleGAN')       # Output directory for the image segmentations produced by CycleGAN
OUTPUT_DIR_UNET = os.path.join(ROOT_DIR, 'Output_Masks_UNet')               # Output directory for the image segmentations produced by UNet
TILE_SIZE_W = 384                                                           # Tile width (images will be tiled since training on the full image is usually not possible due to GPU memory limitations)
TILE_SIZE_H = 384                                                           # Tile height (images will be tiled since training on the full image is usually not possible due to GPU memory limitations)
NUM_SIMULATED_MASKS = 1000                                                  # Minimum number of masks to simulate by WGAN (if there are more "real" images available, more masks will be synthesized, if there rae more simulated masks, real images will be augmented by applying random cropping and mirroring)
RUN_INFERENCE_ON_WHOLE_IMAGE = True                                         # Run inference on whole images instead of image tiles (can help reduce tiling artifacts)
DARK_BACKGROUND = True                                                      # Whether the particles are bright on a dark background (e.g., in SEM or HAADF-STEM) or dark on a bright background (e.g., in Brightfield TEM)

# Options for Training the Networks - for more options see calls to in the individual steps and the parameters in the constructors/methods of the files WassersteinGAN.py, CycleGAN.py, and UNet_Segmentation.py
WGAN_BATCH_SIZE = 64                                                        # Batch size used during WassersteinGAN training
WGAN_EPOCHS = 1000                                                          # Number of training epochs for WassersteinGAN
MAX_PARTICLE_OVERLAP = 0.5                                                  # Maximum overlap of particles in simulated masks (fraction of particle area) - Use a medium to high value for SEM images (e.g., 0.5) and a small value for TEM images (e.g., 0.05)
CYCLEGAN_BATCH_SIZE = 5                                                     # Batch size used during CycleGAN training
CYCLEGAN_EPOCHS = 50                                                        # Number of training epochs for CycleGAN
CYCLEGAN_USE_SKIPS = False                                                  # Use skip connections in CycleGAN (conceptually somewhat similar to identity mappings)
CYCLEGAN_FILTERS = 64                                                       # Number of filters in the first Resnet layer of the CycleGAN Generators
GAUSSIAN_BLUR_AMOUNT = 0.0                                                  # Gaussian Blur added to the generated fake SEM images (can help with checkerboard artifacts or too strong outlines when skip connections/identity mappings are used)
UNET_BATCH_SIZE = 5                                                         # Batch size used during UNet training
UNET_EPOCHS = 50                                                            # Number of training epochs for UNet
UNET_CONTRAST_OPTIMIZATION_RANGE = (0.5, 99.5)                              # Remove "hot" and "cold" pixels by normalizing the contrast range to lie between the two specified percentiles
UNET_FILTERS = 16                                                           # Number of filters in the first UNet layer
USE_DATALOADER = True                                                       # Use a dataloader for training CycleGAN and UNet (enable for very large training sets that cannot be loaded into available CPU memory at once)

# Settings for simulating the fake masks (step 2) - for all options, see WassersteinGAN.WGAN.simulate_masks
MASK_SIMULATION_SETTINGS = dict(
    min_no_of_particles=100,            # Minimum number of particles per image tile (particles discarded because of max_overlap are replaced, unless the tile is too crowded)
    max_no_of_particles=150,            # Maximum number of particles per image tile
    use_perlin_noise=True,              # Use Perlin Noise to simulate particle agglomeration/aggregation
    perlin_noise_threshold=0.5,         # Threshold for Perlin Noise - higher values give smaller patches with more particle aggregation
    perlin_noise_frequency=4,           # Determines the size and number of patches (higher values give more but smaller patches)
    use_normal_distribution=True,       # Use a normal distribution to adjust particle size
    use_random_rotation='DISABLE',      # 'DISABLE': Do not apply any additional rotation; 'RANDOM': Apply additional random rotation; 'PERLIN': Apply 'continuous', spatially correlated random rotations
    grid_type='DISABLE',                # Arrange particles in a grid (DISABLE, HEXAGONAL, CUBIC) - with a grid, min/max_no_of_particles are ignored and the density is set by the grid spacing (and perlin noise)
    max_overlap=MAX_PARTICLE_OVERLAP,   # Maximum overlap of particles in simulated masks (fraction of particle area) - Use a medium to high value for SEM images (e.g., 0.5) and a small value for TEM images (e.g., 0.05)
)

# Particle types: if Input_Images contains subfolders (e.g., Input_Images/TiO2, Input_Images/Au), every subfolder is treated as a separate particle type with
# its own exemplary masks (Input_Masks/TiO2, Input_Masks/Au, ...). Steps 0-5 (WGAN, mask simulation, CycleGAN) are run separately for every particle type, and one
# UNet is trained on the fake images of all particle types (step 6). Images placed directly in Input_Images (next to the subfolders) are treated as the particle
# type "default" (with the masks placed directly in Input_Masks). Without subfolders, everything works as before (a single particle type).
# The settings below can be overridden for individual particle types: all keys of MASK_SIMULATION_SETTINGS, 'dark_background', and 'num_simulated_masks'.
PARTICLE_TYPE_SETTINGS = {
    # 'TiO2': {'min_no_of_particles': 150, 'max_no_of_particles': 200},
    # 'Au': {'min_no_of_particles': 40, 'max_no_of_particles': 60, 'max_overlap': 0.05, 'dark_background': False},
}

################################################################################################################
# Wrapper functions for starting subprocesses (workaround for problems with tensorflow not freeing GPU memory) #
################################################################################################################

use_gpu_for_inference = not RUN_INFERENCE_ON_WHOLE_IMAGE or (USE_GPU_FOR_WHOLE_IMAGE_INFERENCE and RUN_INFERENCE_ON_WHOLE_IMAGE)


def get_type_settings(particle_type: HelperFunctions.ParticleType) -> dict:
    """Settings for a particle type: the defaults, overridden by the entries in PARTICLE_TYPE_SETTINGS."""
    settings = dict(MASK_SIMULATION_SETTINGS, dark_background=DARK_BACKGROUND, num_simulated_masks=NUM_SIMULATED_MASKS)
    overrides = PARTICLE_TYPE_SETTINGS.get(particle_type.name, {}) if particle_type.name else {}
    unknown = sorted(set(overrides) - set(settings))
    if unknown:
        raise ValueError(f'Unknown settings {unknown} for particle type "{particle_type.name}" in PARTICLE_TYPE_SETTINGS. Allowed settings: {sorted(settings)}')
    settings.update(overrides)
    return settings


def start_step_0(particle_type: HelperFunctions.ParticleType) -> None:
    print(f'Step 0 [{particle_type.label}]: Configuring Devices, Initializing Directories, and Preparing Images...')
    settings = get_type_settings(particle_type)
    HelperFunctions.initialize_directories(root_dir=ROOT_DIR, output_dir_cyclegan=particle_type.subdir(OUTPUT_DIR_CYCLEGAN), output_dir_unet=particle_type.subdir(OUTPUT_DIR_UNET), particle_type=particle_type.name)
    HelperFunctions.prepare_images_cycle_gan(root_dir=ROOT_DIR, input_dir_images=particle_type.image_dir, tile_size_w=TILE_SIZE_W, tile_size_h=TILE_SIZE_H, num_simulated_masks=settings['num_simulated_masks'], dark_background=settings['dark_background'], particle_type=particle_type.name)


def start_step_1(particle_type: HelperFunctions.ParticleType) -> None:
    print(f'Step 1 [{particle_type.label}]: Training WGAN...')
    wgan = WassersteinGAN.WGAN(root_dir=ROOT_DIR, allow_memory_growth=ALLOW_MEMORY_GROWTH, use_gpus_no=USE_GPUS_NO, particle_type=particle_type.name, input_dir=particle_type.mask_dir)
    wgan.batch_size = WGAN_BATCH_SIZE                       # Batch size during training
    wgan.epochs = WGAN_EPOCHS                               # Training epochs
    wgan.n_z = 128                                          # Noise vector size
    wgan.start_training()


def start_step_2(particle_type: HelperFunctions.ParticleType) -> None:
    print(f'Step 2 [{particle_type.label}]: Simulating fake masks...')
    settings = get_type_settings(particle_type)
    simulation_settings = {k: v for k, v in settings.items() if k in MASK_SIMULATION_SETTINGS}
    num_masks = max(settings['num_simulated_masks'], len(HelperFunctions.get_image_file_paths_from_directory(os.path.join(HelperFunctions.cycle_gan_dir(ROOT_DIR, particle_type.name), 'data', 'trainA'))))
    w_gan = WassersteinGAN.WGAN(root_dir=ROOT_DIR, allow_memory_growth=ALLOW_MEMORY_GROWTH, use_gpus_no=USE_GPUS_NO, particle_type=particle_type.name, input_dir=particle_type.mask_dir)
    w_gan.n_z = 128                                         # Noise vector size
    w_gan.simulate_masks(no_of_images=num_masks,            # No of fake masks to simulate
                         img_width=TILE_SIZE_W,             # Width of the simulated images
                         img_height=TILE_SIZE_H,            # Height of the simulated images
                         file_prefix=particle_type.file_prefix,  # Prefix for the file names (the particle type, if there are several)
                         **simulation_settings)


def start_step_3(particle_type: HelperFunctions.ParticleType) -> None:
    print(f'Step 3 [{particle_type.label}]: Training CycleGAN...')
    cycle_gan = CycleGAN.CycleGAN(root_dir=ROOT_DIR, image_shape=(TILE_SIZE_H, TILE_SIZE_W, 1), allow_memory_growth=ALLOW_MEMORY_GROWTH, use_gpus_no=USE_GPUS_NO, particle_type=particle_type.name)
    cycle_gan.batch_size = CYCLEGAN_BATCH_SIZE              # Batch size during training
    cycle_gan.epochs = CYCLEGAN_EPOCHS                      # Training epochs
    cycle_gan.use_data_loader = USE_DATALOADER              # Whether to use a dataloader
    cycle_gan.label_smoothing_factor = 0.0                  # Label smoothing factor - set to a small value (e.g., 0.1) to avoid overconfident discriminator guesses and very low discriminator losses (too strong discriminators can be problematic for generators due to the adversarial nature of GANs)
    cycle_gan.gaussian_noise_value = 0.0                    # Set to a small value (e.g., 0.15) to add Gaussian Noise to the discriminator layers (can help against mode collapse and "overtraining" the discriminator)
    cycle_gan.use_skip_connection = CYCLEGAN_USE_SKIPS      # Add a skip connection between the input and output layer in the generator (conceptually similar to identity mappings)
    cycle_gan.lambda_identity_a = 0.5                       # CycleGAN Identity Loss for generator a
    cycle_gan.lambda_identity_b = 0.5                       # CycleGAN Identity Loss for generator b
    cycle_gan.filters = CYCLEGAN_FILTERS                    # Number of filters in first layer of the generators
    cycle_gan.use_binary_crossentropy = False               # Use Binary Crossentropy Loss (instead of MAE) for the generator producing fake masks
    cycle_gan.use_resize_convolution = False                # Use Resize followed by regular Convolution instead of "Transpose Convolutions" (can reduce checkerboard artifacts, but usually results in blurring)
    cycle_gan.full_cycle_gradients = False                  # If True, both generators are updated with the gradients of all losses (original CycleGAN); if False, each generator only gets the gradients of its "own" losses (can reduce shifted masks/hallucinations)
    cycle_gan.cycle_noise_std = 0.0                         # Set to a small value (e.g., 0.05 - 0.1) to add noise to the fake masks in the A->B->A cycle (prevents "hiding" information in the masks, which can cause shifted masks and hallucinated particles)

    cycle_gan.start_training()


def start_step_4(particle_type: HelperFunctions.ParticleType) -> None:
    print(f'Step 4 [{particle_type.label}]: Generating fake training images and segmenting real images with CycleGAN...')
    work_dir = HelperFunctions.cycle_gan_dir(ROOT_DIR, particle_type.name)
    # Generate fake images for training from simulated masks
    cycle_gan = CycleGAN.CycleGAN(root_dir=ROOT_DIR, image_shape=(TILE_SIZE_H, TILE_SIZE_W, 1), allow_memory_growth=ALLOW_MEMORY_GROWTH, use_gpus_no=USE_GPUS_NO, particle_type=particle_type.name)
    cycle_gan.use_skip_connection = CYCLEGAN_USE_SKIPS      # Add a skip connection between the input and output layer in the generator (conceptually similar to identity mappings)
    cycle_gan.filters = CYCLEGAN_FILTERS
    cycle_gan.use_binary_crossentropy = False
    cycle_gan.use_resize_convolution = False

    cycle_gan.run_inference(files=os.path.join(work_dir, 'data', 'trainB'),
                            output_directory=os.path.join(work_dir, 'generate_images', 'A'),
                            source_domain='B',
                            tile_images=False,
                            use_gpu=True)

    # Segment real images with CycleGAN
    cycle_gan.image_shape = (TILE_SIZE_H, TILE_SIZE_W, 1)   # Size of tiles (height, width, channels) (when not running inference on the whole image)
    cycle_gan.run_inference(files=particle_type.image_dir,
                            output_directory=os.path.join(work_dir, 'generate_images', 'B'),
                            source_domain='A',
                            tile_images=not RUN_INFERENCE_ON_WHOLE_IMAGE,
                            min_overlap=2,
                            manage_overlap_mode=2,
                            use_gpu=use_gpu_for_inference)


def start_step_5(particle_type: HelperFunctions.ParticleType) -> None:
    print(f'Step 5 [{particle_type.label}]: Postprocessing CycleGAN Output images...')
    settings = get_type_settings(particle_type)
    work_dir = HelperFunctions.cycle_gan_dir(ROOT_DIR, particle_type.name)
    HelperFunctions.filter_gan_masks(img_path=os.path.join(work_dir, 'generate_images', 'A'),
                                     msk_path=os.path.join(work_dir, 'data', 'trainB'),
                                     out_path=os.path.join(work_dir, 'generate_images', 'Synthetic_Masks_Filtered'),
                                     gaussian_blur_amount=GAUSSIAN_BLUR_AMOUNT,
                                     do_watershed_and_four_connectivity=False,
                                     dark_background=settings['dark_background'],
                                     max_hallucination_fraction=None)   # Set to a value between 0 and 1 (e.g., 0.2) to discard synthetic images in which more than this fraction of the particle area lies outside the mask (hallucinated particles)

    HelperFunctions.filter_gan_masks(img_path=particle_type.image_dir,
                                     msk_path=os.path.join(work_dir, 'generate_images', 'B'),
                                     out_path=particle_type.subdir(OUTPUT_DIR_CYCLEGAN),
                                     do_watershed_and_four_connectivity=True,
                                     dark_background=settings['dark_background'])


def unet_training_dirs(particle_types: list[HelperFunctions.ParticleType]) -> tuple[list[str], list[str]]:
    """Directories with the fake images and corresponding masks of all particle types (used together for training the UNet)."""
    image_dirs = [os.path.join(HelperFunctions.cycle_gan_dir(ROOT_DIR, t.name), 'generate_images', 'A') for t in particle_types]
    mask_dirs = [os.path.join(HelperFunctions.cycle_gan_dir(ROOT_DIR, t.name), 'generate_images', 'Synthetic_Masks_Filtered') for t in particle_types]
    return image_dirs, mask_dirs


def start_step_6a(particle_types: list[HelperFunctions.ParticleType]) -> None:
    print(f'Step 6.a: Train MultiRes UNet (on {len(particle_types)} particle type(s))...')
    image_dirs, mask_dirs = unet_training_dirs(particle_types)
    u_net = UNet_Segmentation.UNet(root_dir=ROOT_DIR, image_dir=image_dirs, mask_dir=mask_dirs, allow_memory_growth=ALLOW_MEMORY_GROWTH, use_gpus_no=USE_GPUS_NO)
    u_net.batch_size = UNET_BATCH_SIZE                                       # Batch size during training
    u_net.epochs = UNET_EPOCHS                                               # Training epochs
    u_net.use_dataloader = USE_DATALOADER                                    # Whether to use a dataloader
    u_net.filters = UNET_FILTERS                                             # Filters in the first layer of the UNet
    u_net.contrast_optimization_range = UNET_CONTRAST_OPTIMIZATION_RANGE     # Contrast optimization range (can be used to remove "hot" and "cold" pixels)
    u_net.run_training()


def start_step_6b(particle_types: list[HelperFunctions.ParticleType]) -> None:
    image_dirs, mask_dirs = unet_training_dirs(particle_types)
    u_net = UNet_Segmentation.UNet(root_dir=ROOT_DIR, image_dir=image_dirs, mask_dir=mask_dirs, allow_memory_growth=ALLOW_MEMORY_GROWTH, use_gpus_no=USE_GPUS_NO)
    u_net.use_dataloader = USE_DATALOADER                                    # Whether to use a dataloader
    u_net.filters = UNET_FILTERS                                             # Filters in the first layer of the UNet
    u_net.image_shape = (TILE_SIZE_H, TILE_SIZE_W)                           # Size of tiles (height, width) (when not running inference on the whole image)
    u_net.contrast_optimization_range = UNET_CONTRAST_OPTIMIZATION_RANGE     # Contrast optimization range (can be used to remove "hot" and "cold" pixels)
    for particle_type in particle_types:                                     # The same (most recent) UNet segments the images of all particle types
        print(f'Step 6.b [{particle_type.label}]: Segment real images with UNet')
        u_net.run_inference(files=particle_type.image_dir,                   # Directory with images to segment
                            output_directory=particle_type.subdir(OUTPUT_DIR_UNET),  # Output directory for segmented images
                            tile_images=not RUN_INFERENCE_ON_WHOLE_IMAGE,    # Whether to tile images
                            threshold=-1,                                    # Threshold applied to segmentation masks (value between [0, 1]; if set to < 0, Otsu thresholding is used)
                            watershed_lines=True,                            # Whether watershed should be done (should usually be enabled, but can be disabled if a lot of oversegmentation occurs)
                            min_distance=9,                                  # Minimum distance that will be split by watershed lines (increase if oversegmentation occurs))
                            min_overlap=2,                                   # Minimum overlap between image tiles
                            manage_overlap_mode=2,                           # What to do in overlapping tile regions (0: Use Maximum, 1: Average, 2: Crop)
                            use_gpu=use_gpu_for_inference)                   # Whether to use the GPU during inference


def run_step(target, *args) -> None:
    """Runs a step in a separate process (and stops the workflow if the step failed)."""
    p = mp.Process(target=target, args=args)
    p.start()
    p.join()
    if p.exitcode != 0:
        raise SystemExit(f'{target.__name__} failed (exit code {p.exitcode}) - stopping the workflow.')


if __name__ == '__main__':
    print(f'Start: {datetime.now()}')
    mp.set_start_method('spawn')

    # Detect the particle types (subfolders of Input_Images) and check the settings before anything is trained
    particle_types = HelperFunctions.get_particle_types(INPUT_DIR_IMAGES, INPUT_DIR_MASKS)
    for t in particle_types:
        get_type_settings(t)
    unknown_types = sorted(set(PARTICLE_TYPE_SETTINGS) - {t.name for t in particle_types})
    if unknown_types:
        print(f'Warning: PARTICLE_TYPE_SETTINGS contains settings for {unknown_types}, but there are no such particle types (subfolders of {INPUT_DIR_IMAGES}).')
    if particle_types[0].name is not None:
        print('Particle types: ' + ', '.join(f'{t.name} ({len(HelperFunctions.get_image_file_paths_from_directory(t.image_dir))} images, {len(HelperFunctions.get_image_file_paths_from_directory(t.mask_dir))} masks)' for t in particle_types))

    for particle_type in particle_types:
        run_step(start_step_0, particle_type)      # Step 0: Configuration and setup
        run_step(start_step_1, particle_type)      # Step 1: Configure and train WGAN
        run_step(start_step_2, particle_type)      # Step 2: Simulate masks
        run_step(start_step_3, particle_type)      # Step 3: Train cycleGAN
        run_step(start_step_4, particle_type)      # Step 4: Simulate fake images and segment real images with cycleGAN
        run_step(start_step_5, particle_type)      # Step 5: Postprocess CycleGAN Output images

    # Step 6: Train UNet on the fake images of all particle types and segment the real images
    run_step(start_step_6a, particle_types)
    run_step(start_step_6b, particle_types)

    print(f'Finished: {datetime.now()}')
