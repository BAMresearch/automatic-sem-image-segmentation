from __future__ import annotations

import os
import math
import warnings
from dataclasses import dataclass
from typing import Callable, Sequence

import PIL.ImageFilter
import numpy as np
import random
from shutil import copy
from scipy import ndimage
from skimage.filters import threshold_otsu, threshold_li
import cv2
from PIL import Image
from tqdm import tqdm

import Measurements
from Measurements import Measure


def warn_multi_gpu_unsupported() -> None:
    warnings.warn('More than one GPU is visible, but multi-GPU training is not supported in this version: keras.distribution.DataParallel is only implemented for the JAX backend in Keras 3. '
                  'Training will run on a single GPU. Set USE_GPUS_NO in StartProcess.py to a single GPU index to silence this warning.')


def normalize_to_range(image: np.ndarray, normalization_range: tuple[float, float] = (0, 1)) -> np.ndarray:
    """Linearly rescales a copy of image to normalization_range (constant images are mapped to the lower bound instead of producing NaNs)."""
    image = np.asarray(image, dtype='float32').copy()
    image -= np.min(image)
    max_value = np.max(image)
    if max_value > 0:
        image /= max_value
    return normalization_range[0] + (normalization_range[1] - normalization_range[0]) * image


def tile_image(img: np.ndarray, tile_size_w: int, tile_size_h: int, min_overlap: int = 2, normalization_range: tuple[float, float] | None = None, normalize_tiles_individually: bool = True) -> np.ndarray:
    image_size_w = img.shape[1]
    image_size_h = img.shape[0]

    no_of_x_tiles = math.ceil(image_size_w / tile_size_w)
    no_of_y_tiles = math.ceil(image_size_h / tile_size_h)

    # If more than 1 tile has to be used introduce at least 'minOverlap' pixel overlap between tiles to avoid edge seams
    if (no_of_x_tiles > 1) and ((tile_size_w - (image_size_w % tile_size_w)) % tile_size_w <= min_overlap):
        no_of_x_tiles += 1
    if (no_of_y_tiles > 1) and ((tile_size_h - (image_size_h % tile_size_h)) % tile_size_h <= min_overlap):
        no_of_y_tiles += 1
    no_of_tiles = no_of_x_tiles * no_of_y_tiles

    img_tiles = np.zeros((no_of_tiles, tile_size_h, tile_size_w, 1), dtype='float32')

    # Tile image if it is bigger than the input tensor (use overlapping tiles), convert to float, normalize to [0, 1]
    k = 0
    for i in range(0, no_of_x_tiles):
        if no_of_x_tiles > 1:
            offset_x = math.ceil(i * (tile_size_w - ((tile_size_w * no_of_x_tiles - image_size_w) / (no_of_x_tiles - 1))))
        else:
            offset_x = 0

        for j in range(0, no_of_y_tiles):
            if no_of_y_tiles > 1:
                offset_y = math.ceil(j * (tile_size_h - ((tile_size_h * no_of_y_tiles - image_size_h) / (no_of_y_tiles - 1))))
            else:
                offset_y = 0

            img_tiles[k, :, :, :] = img[offset_y:min(offset_y + tile_size_h, image_size_h), offset_x:min(offset_x + tile_size_w, image_size_w), :]

            k += 1

    if normalization_range is not None:
        if normalize_tiles_individually:
            for i in range(0, img_tiles.shape[0]):
                img_tiles[i] = normalize_to_range(img_tiles[i], normalization_range)
        else:
            img_min = np.min(img)
            img_range = np.max(img) - img_min
            img_tiles -= img_min
            if img_range > 0:
                img_tiles /= img_range
            img_tiles = normalization_range[0] + (normalization_range[1] - normalization_range[0]) * img_tiles

    return img_tiles


def stitch_image(img: np.ndarray, image_size_w: int, image_size_h: int, min_overlap: int = 2, manage_overlap_mode: int = 2, return_8_bit_image: bool = False) -> np.ndarray:
    input_size_w = img.shape[2]
    input_size_h = img.shape[1]

    no_of_x_tiles = math.ceil(image_size_w / input_size_w)
    no_of_y_tiles = math.ceil(image_size_h / input_size_h)

    # If more than 1 tile has to be used introduce at least 'minOverlap' pixel overlap between tiles to avoid edge seams
    if (no_of_x_tiles > 1) and ((input_size_w - (image_size_w % input_size_w)) % input_size_w <= min_overlap):
        no_of_x_tiles += 1
    if (no_of_y_tiles > 1) and ((input_size_h - (image_size_h % input_size_h)) % input_size_h <= min_overlap):
        no_of_y_tiles += 1

    img_stitched = np.zeros((image_size_h, image_size_w, img.shape[-1]), dtype='float32')
    overlaps = np.zeros_like(img_stitched, dtype='uint8')

    k = 0
    overlap_size_x = 0
    overlap_size_y = 0
    if no_of_x_tiles > 1:
        overlap_size_x = (input_size_w * no_of_x_tiles - image_size_w) // (2 * (no_of_x_tiles - 1))
    if no_of_y_tiles > 1:
        overlap_size_y = (input_size_h * no_of_y_tiles - image_size_h) // (2 * (no_of_y_tiles - 1))

    for i in range(0, no_of_x_tiles):
        if no_of_x_tiles > 1:
            offset_x = math.ceil(i * (input_size_w - ((input_size_w * no_of_x_tiles - image_size_w) / (no_of_x_tiles - 1))))
        else:
            offset_x = 0

        for j in range(0, no_of_y_tiles):
            if no_of_y_tiles > 1:
                offset_y = math.ceil(
                    j * (input_size_h - ((input_size_h * no_of_y_tiles - image_size_h) / (no_of_y_tiles - 1))))
            else:
                offset_y = 0

            if manage_overlap_mode == 0:
                # Take maximum in overlapping regions
                img_stitched[offset_y:min(offset_y + input_size_h, image_size_h), offset_x:min(offset_x + input_size_w, image_size_w), :] = np.maximum(img[k, :, :, :], img_stitched[offset_y:min(offset_y + input_size_h, image_size_h), offset_x:min(offset_x + input_size_w, image_size_w), :])
            elif manage_overlap_mode == 1:
                # Average in overlapping regions
                img_stitched[offset_y:min(offset_y + input_size_h, image_size_h), offset_x:min(offset_x + input_size_w, image_size_w), :] += img[k, :, :, :]
                overlaps[offset_y:min(offset_y + input_size_h, image_size_h), offset_x:min(offset_x + input_size_w, image_size_w), :] += np.ones((input_size_h, input_size_w, img.shape[-1]), dtype='uint8')
            elif manage_overlap_mode == 2:
                # Crop overlapping regions
                if i == 0:
                    cxl = 0 * overlap_size_x  # left
                    cxr = 1 * overlap_size_x  # right
                elif i == no_of_x_tiles - 1:
                    cxl = 1 * overlap_size_x
                    cxr = 0 * overlap_size_x
                else:
                    cxl = 1 * overlap_size_x
                    cxr = 1 * overlap_size_x
                if j == 0:
                    cyt = 0 * overlap_size_y  # top
                    cyb = 1 * overlap_size_y  # bottom
                elif j == no_of_y_tiles - 1:
                    cyt = 1 * overlap_size_y
                    cyb = 0 * overlap_size_y
                else:
                    cyt = 1 * overlap_size_y
                    cyb = 1 * overlap_size_y
                img_stitched[offset_y + cyt:min(offset_y + input_size_h - cyb, image_size_h), offset_x + cxl:min(offset_x + input_size_w - cxr, image_size_w), :] = img[k, cyt:input_size_h - cyb, cxl:input_size_w - cxr, :]

            k += 1

    if manage_overlap_mode == 1:  # Average
        img_stitched = np.asarray(img_stitched / overlaps, dtype='float32')
    else:
        img_stitched = np.asarray(img_stitched, dtype='float32')

    if return_8_bit_image:
        img_stitched = np.asarray(img_stitched * 255, dtype='uint8')

    return img_stitched


def segment(image: np.ndarray, threshold: float, watershed_lines: bool, min_distance: int = 9, use_four_connectivity: bool = True) -> np.ndarray:
    labels = Measurements.Measure.segment(image, threshold, watershed_lines, min_distance, darkBackground=True)
    if use_four_connectivity:
        labels = Measurements.eight_to_four_connected(labels)

    return labels


def load_grayscale_uint8(file_path: str) -> np.ndarray:
    """Loads an image of any bit depth as a 2D 8-bit grayscale image (images that are not 8 bit are rescaled to [0, 255])."""
    img = np.array(Image.open(file_path))
    if img.ndim == 3:
        img = np.average(img[:, :, :3], axis=-1)  # Ignore alpha channel
    if img.dtype != np.uint8:
        img = normalize_to_range(img, (0, 255)).astype('uint8')
    return img


def filter_gan_masks(img_path: str, msk_path: str, out_path: str, threshold_method: Callable[[np.ndarray], float] = threshold_li, do_watershed_and_four_connectivity: bool = True, gaussian_blur_amount: float = 0.0, dark_background: bool = True, max_hallucination_fraction: float | None = None, hallucination_dilation_iterations: int = 3) -> None:
    """Removes particles from the masks that are not (or only faintly) visible in the corresponding images.

    If max_hallucination_fraction is not None, image/mask pairs are also rejected (i.e., no mask is written for them) if more than this fraction of the
    foreground pixels in the image (according to threshold_method) lies outside the (dilated) mask, i.e., if the image contains "hallucinated" particles
    that are labeled as background. This is only meaningful for synthetic images generated from masks.
    """
    num_rejected = 0
    for f in tqdm(get_image_file_paths_from_directory(img_path)):
        f = os.path.split(f)[-1]
        img = load_grayscale_uint8(os.path.join(img_path, f))
        mask = load_grayscale_uint8(os.path.join(msk_path, f))
        if img.shape != mask.shape:
            raise ValueError(f'Image and mask have different shapes for {f}: {img.shape} vs. {mask.shape}. The mask would not be aligned with the image.')
        if do_watershed_and_four_connectivity:
            mask = segment(image=mask, threshold=-1, watershed_lines=True, use_four_connectivity=True)
        m = Measure(mask, darkBackground=dark_background, applyWatershed=False, excludeEdges=False, grayscaleImage=img)
        m.calculateMeanIntensities()
        
        if dark_background:
            m.filterResults('meanIntensity', minValue=threshold_method(img))
        else:
            m.filterResults('meanIntensity', maxValue=threshold_method(img))

        contours = np.zeros(img.shape, dtype='uint8')
        cv2.drawContours(image=contours, contours=m.contours, contourIdx=-1, color=(255, 255, 255), thickness=-1)

        if max_hallucination_fraction is not None:
            threshold = threshold_method(img)
            foreground = img > threshold if dark_background else img < threshold
            covered = ndimage.binary_dilation(contours > 0, iterations=hallucination_dilation_iterations)
            hallucinated_fraction = np.count_nonzero(foreground & ~covered) / max(np.count_nonzero(foreground), 1)
            if hallucinated_fraction > max_hallucination_fraction:
                num_rejected += 1
                continue

        Image.fromarray(contours).save(os.path.join(out_path, f))

        if gaussian_blur_amount > 0:
            img = Image.open(os.path.join(img_path, f))
            img = img.filter(PIL.ImageFilter.GaussianBlur(gaussian_blur_amount))
            img.save(os.path.join(img_path, f))

    if max_hallucination_fraction is not None:
        print(f'Rejected {num_rejected} image/mask pairs with more than {max_hallucination_fraction:.0%} of the foreground outside of the mask (no mask was written for them).')


DEFAULT_PARTICLE_TYPE = 'default'  # Name of the particle type for images placed directly in Input_Images when there are also subfolders with other particle types


@dataclass(frozen=True)
class ParticleType:
    """A particle type with its input directories. name is None if there are no particle type subfolders (single type, same behavior as before v1.3.0)."""
    name: str | None
    image_dir: str
    mask_dir: str

    def subdir(self, base_dir: str) -> str:
        """Returns the (working or output) directory of this particle type below base_dir (or base_dir itself if there is only a single type)."""
        return os.path.join(base_dir, self.name) if self.name else base_dir

    @property
    def file_prefix(self) -> str:
        """Prefix for the names of the files generated for this particle type (e.g., simulated masks and fake images)."""
        return f'{self.name}_' if self.name else ''

    @property
    def label(self) -> str:
        return self.name if self.name else '(single particle type)'


def get_particle_types(input_dir_images: str, input_dir_masks: str) -> list[ParticleType]:
    """Detects the particle types from the directory structure of the input directories.

    - If Input_Images contains no subfolders with images, all images and masks are used as a single type (same behavior as before v1.3.0).
    - Otherwise, each subfolder of Input_Images (with images) is one particle type, and Input_Masks must contain a subfolder with the same name (with masks).
      Images placed directly in Input_Images form an additional particle type named DEFAULT_PARTICLE_TYPE, which uses the masks placed directly in Input_Masks.
    Raises a ValueError (before anything is trained) if the directory structure is inconsistent.
    """
    if not os.path.isdir(input_dir_images):
        raise ValueError(f'Input image directory {input_dir_images} does not exist.')
    if not os.path.isdir(input_dir_masks):
        raise ValueError(f'Input mask directory {input_dir_masks} does not exist.')
    image_subdirs = sorted(d for d in os.listdir(input_dir_images) if os.path.isdir(os.path.join(input_dir_images, d)) and get_image_file_paths_from_directory(os.path.join(input_dir_images, d)))
    loose_images = get_image_file_paths_from_directory(input_dir_images)
    loose_masks = get_image_file_paths_from_directory(input_dir_masks)

    if not image_subdirs:
        if not loose_images:
            raise ValueError(f'No images found in {input_dir_images}.')
        if not loose_masks:
            raise ValueError(f'No masks found in {input_dir_masks}.')
        return [ParticleType(None, input_dir_images, input_dir_masks)]

    particle_types = []
    errors = []
    for name in image_subdirs:
        mask_dir = os.path.join(input_dir_masks, name)
        if not os.path.isdir(mask_dir) or not get_image_file_paths_from_directory(mask_dir):
            errors.append(f'Particle type "{name}": no masks found in {mask_dir} (every subfolder of {input_dir_images} needs a subfolder with the same name and exemplary masks in {input_dir_masks}).')
        particle_types.append(ParticleType(name, os.path.join(input_dir_images, name), mask_dir))
    if loose_images:
        if DEFAULT_PARTICLE_TYPE in image_subdirs:
            errors.append(f'The images placed directly in {input_dir_images} are used as particle type "{DEFAULT_PARTICLE_TYPE}", but there is also a subfolder with this name. Please move the images into a subfolder.')
        if not loose_masks:
            errors.append(f'The images placed directly in {input_dir_images} are used as particle type "{DEFAULT_PARTICLE_TYPE}", which needs exemplary masks placed directly in {input_dir_masks}, but there are none.')
        particle_types.append(ParticleType(DEFAULT_PARTICLE_TYPE, input_dir_images, input_dir_masks))
    if errors:
        raise ValueError('Inconsistent particle type directories:\n  ' + '\n  '.join(errors))

    unused_mask_dirs = sorted(d for d in os.listdir(input_dir_masks) if os.path.isdir(os.path.join(input_dir_masks, d)) and d not in image_subdirs)
    if unused_mask_dirs:
        print(f'Note: the mask subfolders {unused_mask_dirs} have no matching image subfolder and are ignored.')
    return particle_types


def wgan_dir(root_dir: str, particle_type: str | None = None) -> str:
    """Working directory of the WGAN (of a particle type)."""
    return os.path.join(root_dir, '1_WGAN', particle_type) if particle_type else os.path.join(root_dir, '1_WGAN')


def cycle_gan_dir(root_dir: str, particle_type: str | None = None) -> str:
    """Working directory of the CycleGAN (of a particle type)."""
    return os.path.join(root_dir, '2_CycleGAN', particle_type) if particle_type else os.path.join(root_dir, '2_CycleGAN')


def initialize_directories(root_dir: str, output_dir_cyclegan: str, output_dir_unet: str, particle_type: str | None = None) -> None:
    """Creates the working directories of all steps (for a particle type, the WGAN and CycleGAN directories are subfolders of 1_WGAN and 2_CycleGAN)."""
    w_dir = wgan_dir(root_dir, particle_type)
    c_dir = cycle_gan_dir(root_dir, particle_type)
    for d in (os.path.join(w_dir, 'Output_Images'), os.path.join(w_dir, 'Models'),
              os.path.join(c_dir, 'images'), os.path.join(c_dir, 'Models'),
              os.path.join(c_dir, 'data', 'trainA'), os.path.join(c_dir, 'data', 'trainB'), os.path.join(c_dir, 'data', 'testA'), os.path.join(c_dir, 'data', 'testB'),
              os.path.join(c_dir, 'generate_images', 'A'), os.path.join(c_dir, 'generate_images', 'B'), os.path.join(c_dir, 'generate_images', 'Synthetic_Masks_Filtered'),
              output_dir_cyclegan,
              os.path.join(root_dir, '3_UNet', 'Models'),
              output_dir_unet):
        os.makedirs(d, exist_ok=True)


def prepare_images_cycle_gan(root_dir: str, input_dir_images: str, tile_size_w: int = 384, tile_size_h: int = 384, num_simulated_masks: int = 1000, dark_background: bool = True, particle_type: str | None = None) -> None:
    def is_foreground_tile(raw_tile: np.ndarray, raw_image: np.ndarray) -> bool:
        # Filter out tiles that show mainly background for training (compare raw intensities, i.e., before the tiles are contrast-stretched)
        if dark_background:
            return bool(np.mean(raw_tile) >= 1.1 * np.mean(raw_image))
        else:
            return bool(np.mean(raw_tile) <= 0.9 * np.mean(raw_image))

    def to_uint8_tile(raw_tile: np.ndarray) -> np.ndarray:
        # Every tile (regular and augmented) is contrast-stretched individually to [0, 255], so all images in domain A have the same intensity distribution
        return normalize_to_range(raw_tile, (0, 255)).astype('uint8')

    train_a_dir = os.path.join(cycle_gan_dir(root_dir, particle_type), 'data', 'trainA')

    # Tile SEM Images to correct Size
    input_imgs = load_and_preprocess_images(input_dir_or_filelist=input_dir_images, normalization_range=None, output_channels=1, return_as_numpy=False)
    input_filenames = get_image_file_paths_from_directory(input_dir_images)
    for i, input_img in enumerate(input_imgs):
        if input_img.shape[0] < tile_size_h or input_img.shape[1] < tile_size_w:
            print(f'Skipping {input_filenames[i]}: image size {input_img.shape[1]}x{input_img.shape[0]} is smaller than the tile size {tile_size_w}x{tile_size_h}.')
            continue
        raw_tiles = tile_image(input_img, tile_size_w, tile_size_h, normalization_range=None, min_overlap=0)
        f = os.path.split(input_filenames[i])[-1]
        ext = os.path.splitext(f)[-1]
        for j, raw_tile in enumerate(raw_tiles):
            if is_foreground_tile(raw_tile, input_img):
                Image.fromarray(to_uint8_tile(raw_tile)[:, :, 0]).save(os.path.join(train_a_dir, f.replace(ext, f'-{j}{ext}')))

    # Choose 5 random files for testing
    train_a_filenames = get_image_file_paths_from_directory(train_a_dir)
    assert len(train_a_filenames) > 0, 'No image tiles were created for training. Check the tile size and the dark_background setting.'
    test_img = random.sample(train_a_filenames, min(5, len(train_a_filenames)))
    output_dir = os.path.join(cycle_gan_dir(root_dir, particle_type), 'data', 'testA')
    for f in test_img:
        copy(f, output_dir)

    # Make sure there are the same number of images from each domain
    num_images_a = len(train_a_filenames)

    # If there are less image tiles than the requested number of simulated masks, use random crops/augmentations to match the number of masks
    if num_images_a < num_simulated_masks:
        # Random crops require images that are larger than the tile size
        candidates = [k for k, img in enumerate(input_imgs) if img.shape[0] > tile_size_h + 1 and img.shape[1] > tile_size_w + 1]
        if len(candidates) == 0:
            print('Data augmentation skipped: no input image is larger than the tile size.')
            return

        print('Performing data augmentation...')
        num_needed = num_simulated_masks - num_images_a
        max_attempts = 100 * num_needed  # Avoid an infinite loop if (almost) no random crop passes the background filter
        i = 0
        attempts = 0
        with tqdm(total=num_needed) as pbar:
            while i < num_needed and attempts < max_attempts:
                attempts += 1
                r = random.choice(candidates)
                f = os.path.split(input_filenames[r])[-1]
                ext = os.path.splitext(f)[-1]
                input_img = input_imgs[r]
                a = random.randint(0, input_img.shape[0] - tile_size_h - 1)
                b = random.randint(0, input_img.shape[1] - tile_size_w - 1)
                raw_tile = input_img[a:a + tile_size_h, b:b + tile_size_w]
                if random.random() > 0.5:
                    raw_tile = np.fliplr(raw_tile)
                if random.random() > 0.5:
                    raw_tile = np.flipud(raw_tile)

                if is_foreground_tile(raw_tile, input_img):
                    Image.fromarray(to_uint8_tile(raw_tile)[:, :, 0]).save(os.path.join(train_a_dir, f.replace(ext, f'-aug_{i}{ext}')))
                    i += 1
                    pbar.update(1)
        if i < num_needed:
            print(f'Warning: only {i} of {num_needed} augmented tiles could be created (too many random crops showed mainly background).')


def get_image_file_paths_from_directory(directory: str) -> list[str]:
    return [os.path.join(directory, file) for file in os.listdir(directory) if file.endswith('.tif') or file.endswith('.tiff') or file.endswith('.png') or file.endswith('.bmp') or file.endswith('.jpg') or file.endswith('.jpeg') or file.endswith('.gif')]


def load_and_preprocess_images(input_dir_or_filelist: str | os.PathLike | Sequence[str], threshold_value: float | None = None, normalization_range: tuple[float, float] | None = (-1, 1), output_channels: int = 1, contrast_optimization_range: tuple[float, float] | None = None, return_as_numpy: bool = True) -> np.ndarray | list[np.ndarray]:
    images = []
    if isinstance(input_dir_or_filelist, str) or isinstance(input_dir_or_filelist, os.PathLike):
        if os.path.isdir(input_dir_or_filelist):
            file_list = get_image_file_paths_from_directory(input_dir_or_filelist)
        else:
            file_list = [input_dir_or_filelist, ]
    else:
        file_list = input_dir_or_filelist

    for file in file_list:
        image = np.array(Image.open(file), dtype='float32')

        assert len(image.shape) >= 2 and len(image.shape) <= 3 and output_channels in (1, 3), 'Invalid Image format'

        if len(image.shape) == 3 and image.shape[-1] == 4:  # drop alpha channel
            image = image[:, :, :3]
        if len(image.shape) == 3 and output_channels == 1:  # convert to grayscale (simply average here)
            image = np.average(image, -1)
        if len(image.shape) == 2:
            image = image[:, :, np.newaxis]
            if output_channels == 3:
                image = np.repeat(image, 3, axis=-1)

        if contrast_optimization_range is not None and contrast_optimization_range[0] > 0 and contrast_optimization_range[1] < 100:
            lb = np.percentile(image, contrast_optimization_range[0])
            ub = np.percentile(image, contrast_optimization_range[1])
            image = np.where(image <= lb, lb, image)
            image = np.where(image >= ub, ub, image)

        if normalization_range is not None:
            image -= np.min(image)
            max_value = np.max(image)
            if max_value > 0:  # avoid NaNs for constant images (e.g., empty masks)
                image /= max_value
            if threshold_value is not None:
                image = image > threshold_value
            image = normalization_range[0] + (normalization_range[1] - normalization_range[0]) * image

        images.append(image)

    if return_as_numpy:
        return np.array(images, dtype='float32')
    else:
        return images